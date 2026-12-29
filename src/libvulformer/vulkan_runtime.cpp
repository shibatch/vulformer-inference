#include "core/diagnostic_record.hpp"
#include "core/diagnostic_exception.hpp"
#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "core/keyed_first_use.hpp"
#include "core/process_fatal.hpp"

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/vulkan_kernel_requirements.hpp"
#include "vulkan_dispatch.hpp"
#include "vulkan_runtime.hpp"
#include "execution/vulkan_provider/vulkan_startup_cache.hpp"
#include "core/development_result.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <iomanip>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef __linux__
#include <dirent.h>
#include <sys/resource.h>
#endif

namespace vulformer {
namespace {
// Non-owning diagnostic inventory. Registration/removal encloses the runtime's
// complete timing-owner lifetime; the mutex protects snapshot reads from teardown.
struct TimingInventory {
  std::mutex mutex;
  std::vector<const VulkanRuntime *> runtimes;
};

const std::shared_ptr<TimingInventory> &timing_inventory() {
  static const auto inventory = std::make_shared<TimingInventory>();
  return inventory;
}
}
std::vector<VulkanTimingAggregateSnapshot> live_vulkan_kernel_timing_snapshot() {
  std::vector<VulkanTimingAggregateSnapshot> result;
  // O(R*K), R live runtimes and K kernel aggregate slots. Snapshot takes each
  // aggregate mutex, but performs no driver calls, GPU wait or output here.
  auto &inventory = *timing_inventory();
  std::lock_guard lock(inventory.mutex);
  for (const auto *runtime : inventory.runtimes) {
    auto rows = runtime->timing_snapshot();
    result.insert(result.end(), rows.begin(), rows.end());
  }
  return result;
}


// One construction thread owns one active capture. Destruction can retire
// its live charges after the frozen request-capacity baseline is published.
struct VulkanRequestHeapCapacityCaptureState {
  VulkanRuntime *runtime = nullptr;
  std::thread::id thread;
  mutable std::mutex mutex;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> retained_by_heap{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> live_device_local_by_heap{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> capacity_by_heap{};
  bool active = true;
};

namespace {

// Storage allocations are addressable from every compute family. Apply the
// same usage to requirement probes and real allocations so budgeting does not
// describe a different allocation class from the one bound by the runtime.
vk::BufferUsageFlags addressable_buffer_usage(vk::BufferUsageFlags usage) {
  if (usage & vk::BufferUsageFlagBits::eStorageBuffer)
    usage |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
  return usage;
}

// Fixed-storage halfword writes use a 32-bit compare-exchange. Keep the
// caller's logical byte count while making its final physical word valid.
vk::DeviceSize physical_buffer_size(vk::DeviceSize size,
                                    vk::BufferUsageFlags usage) {
  if (!(usage & vk::BufferUsageFlagBits::eStorageBuffer))
    return size;
  const auto rounded = checked::try_add(size, vk::DeviceSize{3});
  if (!rounded)
    throw std::overflow_error("Vulkan storage buffer size overflows");
  return rounded.value() & ~vk::DeviceSize{3};
}

thread_local VulkanRuntime *pinned_command_pool_runtime = nullptr;
thread_local VulkanCommandPoolLane *pinned_command_pool_lane = nullptr;
thread_local VulkanRuntime *pinned_descriptor_sequence_runtime = nullptr;
thread_local std::uint64_t pinned_descriptor_sequence_identity = 0;
thread_local std::size_t pinned_descriptor_sequence_ordinal = 0;
thread_local std::shared_ptr<VulkanRequestHeapCapacityCaptureState>
    active_request_capacity_capture;

// Descriptor retention is valid only when the complete Vulkan buffer view is
// unchanged; a matching handle with a different offset or range is distinct.
bool same_descriptor_buffer_binding(const vk::DescriptorBufferInfo &left,
                                    const vk::DescriptorBufferInfo &right) {
  return left.buffer == right.buffer && left.offset == right.offset &&
         left.range == right.range;
}

// A retained graph has already made ordinal topology authoritative. Preserve
// the exact conflicting state before termination so an asynchronous service
// destructor cannot mask the initiating ownership error.
[[noreturn]] void descriptor_sequence_topology_fault(
    std::uint64_t sequence, std::size_t ordinal, bool in_use, bool free_linked,
    std::uintptr_t expected_layout, std::uintptr_t actual_layout,
    std::uint32_t expected_descriptors, std::uint32_t actual_descriptors,
    std::size_t expected_bindings, std::size_t actual_bindings) noexcept {
  const std::array context{
      ProcessFatalContextValue{"sequence", sequence},
      ProcessFatalContextValue{"ordinal", ordinal},
      ProcessFatalContextValue{"in_use", in_use},
      ProcessFatalContextValue{"free_linked", free_linked},
      ProcessFatalContextValue{"expected_layout", expected_layout},
      ProcessFatalContextValue{"actual_layout", actual_layout},
      ProcessFatalContextValue{"expected_descriptors", expected_descriptors},
      ProcessFatalContextValue{"actual_descriptors", actual_descriptors},
      ProcessFatalContextValue{"expected_bindings", expected_bindings},
      ProcessFatalContextValue{"actual_bindings", actual_bindings}};
  process_fatal_invariant_with_context("Vulkan descriptor sequence topology",
                                       context);
}

void retain_captured_allocation(
    const std::shared_ptr<VulkanRequestHeapCapacityCaptureState> &state,
    std::uint64_t bytes, std::uint32_t heap, bool device_local) {
  if (!state)
    return;
  std::lock_guard lock(state->mutex);
  if (!state->active)
    return;
  if (heap >= VK_MAX_MEMORY_HEAPS)
    process_fatal_invariant("Vulkan captured allocation heap");
  const auto next = checked::try_add(state->retained_by_heap[heap], bytes);
  if (!next)
    process_fatal_invariant("Vulkan captured allocation overflow");
  state->retained_by_heap[heap] = next.value();
  if (device_local)
    state->live_device_local_by_heap[heap] += bytes;
}

void release_captured_allocation(
    const std::shared_ptr<VulkanRequestHeapCapacityCaptureState> &state,
    std::uint64_t bytes, std::uint32_t heap, bool device_local) noexcept {
  if (!state)
    return;
  std::lock_guard lock(state->mutex);
  if (heap >= VK_MAX_MEMORY_HEAPS || state->retained_by_heap[heap] < bytes ||
      (device_local && state->live_device_local_by_heap[heap] < bytes))
    process_fatal_invariant("Vulkan captured allocation underflow");
  state->retained_by_heap[heap] -= bytes;
  if (device_local)
    state->live_device_local_by_heap[heap] -= bytes;
}

// Parse one canonical nonnegative decimal index without accepting aliases.
std::optional<std::size_t> parse_device_index(std::string_view value) noexcept {
  if (value.empty())
    return std::nullopt;
  std::size_t index = 0;
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), index);
  if (error != std::errc() || end != value.data() + value.size() ||
      (value.size() > 1 && value.front() == '0'))
    return std::nullopt;
  return index;
}

VulkanPhysicalDeviceClass device_class(vk::PhysicalDeviceType type) noexcept {
  switch (type) {
  case vk::PhysicalDeviceType::eIntegratedGpu:
    return VulkanPhysicalDeviceClass::Integrated;
  case vk::PhysicalDeviceType::eDiscreteGpu:
    return VulkanPhysicalDeviceClass::Discrete;
  case vk::PhysicalDeviceType::eVirtualGpu:
    return VulkanPhysicalDeviceClass::Virtual;
  case vk::PhysicalDeviceType::eCpu:
    return VulkanPhysicalDeviceClass::Cpu;
  default:
    return VulkanPhysicalDeviceClass::Other;
  }
}

// Query the device identity without allocating a logical device or queue.
std::array<std::uint8_t, VK_UUID_SIZE>
query_vulkan_device_uuid(vk::PhysicalDevice device) {
  VkPhysicalDeviceIDProperties identity{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 properties{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  properties.pNext = &identity;
  vkGetPhysicalDeviceProperties2(static_cast<VkPhysicalDevice>(device),
                                 &properties);
  std::array<std::uint8_t, VK_UUID_SIZE> result;
  std::copy_n(identity.deviceUUID, result.size(), result.begin());
  return result;
}

std::optional<std::uint64_t>
integrated_dedicated_memory_bytes(vk::PhysicalDevice device,
                                  bool properties2_available) {
#ifdef __linux__
  if (!properties2_available)
    return std::nullopt;
  const auto extensions = device.enumerateDeviceExtensionProperties();
  if (std::none_of(extensions.begin(), extensions.end(), [](const auto &entry) {
        return std::strcmp(entry.extensionName.data(),
                           VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME) == 0;
      }))
    return std::nullopt;
  vk::PhysicalDeviceDrmPropertiesEXT drm;
  vk::PhysicalDeviceProperties2 properties;
  properties.pNext = &drm;
  device.getProperties2(&properties);
  const auto major = drm.hasPrimary ? drm.primaryMajor : drm.renderMajor;
  const auto minor = drm.hasPrimary ? drm.primaryMinor : drm.renderMinor;
  if ((!drm.hasPrimary && !drm.hasRender) || major < 0 || minor < 0)
    return std::nullopt;
  const auto path = std::filesystem::path("/sys/dev/char") /
                    (std::to_string(major) + ":" + std::to_string(minor)) /
                    "device/mem_info_vram_total";
  std::ifstream stream(path);
  std::uint64_t bytes = 0;
  if (stream >> bytes && bytes != 0)
    return bytes;
#else
  (void)device;
  (void)properties2_available;
#endif
  return std::nullopt;
}

// Bracket owned Vulkan calls only while a level-three bootstrap scope lives.
// Preserve Vulkan-Hpp's return/exception contract and keep numeric failures at
// their first boundary. No retry, alternate driver call or resource is added.
// The existing log sink can perform I/O; startup tracing is deliberately opt-in.
template <class Function>
decltype(auto) startup_vulkan_call(const char *call, int device,
                                  std::uint64_t runtime, std::uint64_t bytes,
                                  Function &&function) {
  const bool observed = execution_diagnostic_startup_logging_enabled();
  const auto begin = observed ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
  const auto elapsed = [&]() -> std::uint64_t {
    return observed ? static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count()) : 0;
  };
  execution_startup_diagnostic("vulkan", call, "begin", device, runtime, bytes);
  try {
    if constexpr (std::is_void_v<decltype(function())>) {
      function();
      execution_startup_diagnostic("vulkan", call, "end", device, runtime,
                                    bytes, {}, elapsed());
      return;
    } else {
      decltype(auto) result = function();
      std::optional<int> code;
      if constexpr (std::is_same_v<std::remove_cvref_t<decltype(result)>, vk::Result>)
        code = static_cast<int>(result);
      else if constexpr (requires { static_cast<int>(result.result); })
        code = static_cast<int>(result.result);
      execution_startup_diagnostic("vulkan", call,
                                    code && *code < 0 ? "error" : "end",
                                    device, runtime, bytes, code, elapsed());
      return result;
    }
  } catch (const vk::SystemError &error) {
    execution_startup_diagnostic("vulkan", call, "error", device, runtime,
                                  bytes, error.code().value(), elapsed());
    throw;
  } catch (...) {
    execution_startup_diagnostic("vulkan", call, "host-exception", device,
                                  runtime, bytes, {}, elapsed());
    throw;
  }
}

struct VulkanInstanceAuthority {
  std::shared_ptr<const vk::UniqueInstance> instance;
  bool properties2_available = false;
  std::uint32_t api_version = VK_API_VERSION_1_0;
};

// Observe the driver's first enumeration failure without replacing Vulkan-Hpp's
// count/fill/INCOMPLETE protocol or its typed exception. The dispatcher borrows
// the normal loader and immutable call context; it retains no Vulkan resources.
class PhysicalDeviceEnumerationDiagnostics final
    : public VULKAN_HPP_DEFAULT_DISPATCHER_TYPE {
public:
  PhysicalDeviceEnumerationDiagnostics(const char *caller,
                                       std::uint32_t api_version)
      : VULKAN_HPP_DEFAULT_DISPATCHER_TYPE(VULKAN_HPP_DEFAULT_DISPATCHER),
        caller_(caller), api_version_(api_version) {}

  VkResult
  vkEnumeratePhysicalDevices(VkInstance instance, std::uint32_t *count,
                             VkPhysicalDevice *devices) const noexcept {
    // The count-query output is uninitialized until the driver succeeds.
    // Only the fill call has a meaningful supplied capacity on failure.
    const auto capacity = devices ? *count : 0;
    const auto phase = devices ? "vkEnumeratePhysicalDevices.fill"
                               : "vkEnumeratePhysicalDevices.count";
    execution_startup_diagnostic("vulkan", phase, "begin");
    const auto result =
        VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumeratePhysicalDevices(
            instance, count, devices);
    execution_startup_diagnostic("vulkan", phase,
        result < 0 ? "error" : "end", -1, 0, 0, static_cast<int>(result));
    if (result < 0)
      emit_diagnostic_printf(
                   "Vulkan physical-device enumeration failed: caller=%s "
                   "phase=%s result=%d instance_api=%u supplied_capacity=%u\n",
                   caller_, devices ? "fill" : "count", int(result),
                   api_version_, capacity);
    return result;
  }

private:
  const char *const caller_;
  const std::uint32_t api_version_;
};

// Discovery and execution borrow one immutable process instance. Keep its ICD
// modules loaded across logical-runtime gaps: repeatedly unloading/reloading
// the NVIDIA TLS module can exhaust the loader's static TLS reserve and remove
// an otherwise healthy GPU from enumeration. Logical devices, queues and their
// resources still belong exclusively to each ordinary runtime.
const VulkanInstanceAuthority &acquire_vulkan_instance() {
  static const VulkanInstanceAuthority authority = [] {
    std::uint32_t loader_api_version = VK_API_VERSION_1_0;
    const auto enumerate_instance_version =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(
            VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (enumerate_instance_version) {
      execution_startup_diagnostic("vulkan", "vkEnumerateInstanceVersion", "begin");
      const auto result = enumerate_instance_version(&loader_api_version);
      execution_startup_diagnostic("vulkan", "vkEnumerateInstanceVersion",
          result == VK_SUCCESS ? "end" : "error", -1, 0, 0, static_cast<int>(result));
      if (result != VK_SUCCESS) {
        emit_diagnostic_printf("VULKAN_INSTANCE_VERSION_FALLBACK severity=warning count=1 result=%d "
                               "replacement_api=%u\n", int(result), VK_API_VERSION_1_0);
        loader_api_version = VK_API_VERSION_1_0;
      }
    }
    const auto instance_api_version =
        std::min(loader_api_version, std::uint32_t{VK_API_VERSION_1_3});
    const auto instance_extensions = startup_vulkan_call(
        "vkEnumerateInstanceExtensionProperties", -1, 0, 0,
        [] { return vk::enumerateInstanceExtensionProperties(); });
    const auto properties2_extension_available = std::any_of(
        instance_extensions.begin(), instance_extensions.end(),
        [](const auto &extension) {
          return std::strcmp(
                     extension.extensionName.data(),
                     VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME) ==
                 0;
        });
    const auto properties2_available =
        instance_api_version >= VK_API_VERSION_1_1 ||
        properties2_extension_available;
    const char *properties2_extension =
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME;
    vk::ApplicationInfo application_info;
    application_info.pApplicationName = "vulformer";
    application_info.apiVersion = instance_api_version;
    vk::InstanceCreateInfo instance_info;
    instance_info.pApplicationInfo = &application_info;
    if (properties2_extension_available) {
      instance_info.enabledExtensionCount = 1;
      instance_info.ppEnabledExtensionNames = &properties2_extension;
    }
    return VulkanInstanceAuthority{std::make_shared<const vk::UniqueInstance>(
        startup_vulkan_call("vkCreateInstance", -1, 0, 0,
            [&] { return vk::createInstanceUnique(instance_info); })),
                                   properties2_available, instance_api_version};
  }();
  return authority;
}

std::atomic<std::uint64_t> next_vulkan_buffer_identity{1};
std::atomic<std::uint64_t> next_vulkan_runtime_identity{1};
constexpr std::uint64_t kDiagnosticClockCalibrationSubmissionCadence = 256;
} // namespace

// Serialize live and future heap charges across logical runtimes addressing
// the same physical device; request and allocation ownership stays local.
struct VulkanPhysicalDeviceBudgetState {
  std::mutex mutex;
  std::condition_variable progress;
  std::uint64_t progress_generation = 1;
  std::size_t capacity_waiters = 0;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> first_waiting_capacity{};
  void notify_progress_locked() noexcept {
    if (++progress_generation == 0)
      process_fatal_invariant("Vulkan allocation progress exhausted");
    progress.notify_all();
  }
  std::uint32_t vendor_id = 0;
  std::uint32_t device_id = 0;
  std::uint32_t driver_version = 0;
  std::uint32_t api_version = 0;
  std::string device_name;
  std::array<std::uint8_t, VK_UUID_SIZE> pipeline_cache_uuid{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> heap_capacities{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> physical_heap_sizes{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> driver_capacities{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> driver_budgets{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> driver_usage{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> observed_allocation_ceilings{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> driver_margins{};
  // A timing-aware service can use a private context on this same heap.
  // Default budget policy follows the physical owner, rather than discovery.
  std::array<std::atomic<bool>, VK_MAX_MEMORY_HEAPS>
      deferred_default_submission_headroom{};
  std::uint64_t default_submission_headroom_mib(
      std::size_t heap, bool query_driver_budget) const noexcept {
    const auto physical = physical_heap_sizes[heap];
    const auto reported = query_driver_budget ? driver_budgets[heap] : physical;
    const auto available = capacity(heap);
    const auto live = live_by_heap[heap];
    const auto future = future_by_heap[heap];
    const auto unclaimed = live <= available && future <= available - live
                               ? available - live - future : 0;
    return vulkan_default_submission_headroom_mib(physical, reported, unclaimed);
  }
  std::uint64_t raw_allocation_capacity(std::size_t heap) const noexcept {
    return std::min(heap_capacities[heap], observed_allocation_ceilings[heap]);
  }
  std::uint64_t allocation_capacity(std::size_t heap) const noexcept {
    const auto raw = raw_allocation_capacity(heap);
    return raw > driver_margins[heap] ? raw - driver_margins[heap] : 0;
  }
  std::uint64_t capacity(std::size_t heap) const noexcept {
    const auto raw =
        std::min(raw_allocation_capacity(heap), driver_capacities[heap]);
    return raw > driver_margins[heap] ? raw - driver_margins[heap] : 0;
  }
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> live_by_heap{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> future_by_heap{};
  std::array<std::atomic<std::uint64_t>, VK_MAX_MEMORY_HEAPS> published_charge{};
  void publish_charge_locked(std::size_t heap) noexcept {
    const auto charge = checked::try_add(live_by_heap[heap], future_by_heap[heap]);
    if (!charge)
      process_fatal_invariant("physical Vulkan heap charge overflows");
    published_charge[heap].store(charge.value(), std::memory_order_release);
  }
};

// The opt-in VMEM inventory is observational: no admission or allocation
// decision reads it. A fixed row cap bounds distinct source/size classes.
struct VulkanAllocationTraceState {
  using Key =
      std::tuple<std::string_view, std::string_view, std::uint_least32_t,
                 std::uint32_t, std::uint32_t, std::uint32_t>;
  static constexpr std::size_t kMaxSiteRows = 1024;
  mutable std::mutex mutex;
  std::map<Key, std::size_t> indices;
  std::vector<VulkanAllocationTraceRow> rows;
  std::uint64_t allocations = 0;
  std::uint64_t releases = 0;
  std::uint64_t allocated_bytes = 0;
  std::uint64_t live_allocations = 0;
  std::uint64_t peak_live_allocations = 0;
  std::uint64_t live_bytes = 0;
  std::uint64_t peak_live_bytes = 0;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> live_by_heap{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> peak_by_heap{};
  bool active = true;
  bool truncated = false;

  VulkanAllocationTraceState() {
    rows.push_back({.file = "<other allocation sites>"});
  }
};

namespace {
const char *allocation_trace_source_name(const std::string &path) noexcept {
  const auto separator = path.find_last_of("/\\");
  return separator == std::string::npos ? path.c_str()
                                        : path.c_str() + separator + 1;
}

void emit_feature_fallback(std::string_view event, std::uint64_t runtime,
                           std::string_view device, std::string_view feature,
                           std::string_view reason, std::string_view replacement,
                           std::uint64_t selections) {
  std::ostringstream record;
  record << event << " severity=warning runtime=" << runtime
         << " device=" << std::quoted(device)
         << " feature=" << std::quoted(feature)
         << " reason=" << std::quoted(reason)
         << " selected=" << std::quoted(replacement)
         << " selection_count=" << selections << '\n';
  emit_diagnostic_record(record.str());
}

// Bind one process-local device index to its Vulkan 1.0 device signature and
// heap layout without requiring the optional properties2 query.
std::shared_ptr<VulkanPhysicalDeviceBudgetState> physical_device_budget(
    int device_index, const vk::PhysicalDeviceProperties &properties,
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &heap_capacities) {
  static std::mutex registry_mutex;
  static std::map<int, std::weak_ptr<VulkanPhysicalDeviceBudgetState>> registry;
  std::lock_guard lock(registry_mutex);
  std::array<std::uint8_t, VK_UUID_SIZE> pipeline_cache_uuid{};
  std::copy_n(properties.pipelineCacheUUID.data(), VK_UUID_SIZE,
              pipeline_cache_uuid.begin());
  if (auto existing = registry[device_index].lock()) {
    if (existing->vendor_id != properties.vendorID ||
        existing->device_id != properties.deviceID ||
        existing->driver_version != properties.driverVersion ||
        existing->api_version != properties.apiVersion ||
        existing->device_name != properties.deviceName.data() ||
        existing->pipeline_cache_uuid != pipeline_cache_uuid ||
        existing->physical_heap_sizes != heap_capacities)
      throw std::runtime_error(
          "Vulkan physical-device budget identity changed");
    return existing;
  }
  auto budget = std::make_shared<VulkanPhysicalDeviceBudgetState>();
  budget->vendor_id = properties.vendorID;
  budget->device_id = properties.deviceID;
  budget->driver_version = properties.driverVersion;
  budget->api_version = properties.apiVersion;
  budget->device_name = properties.deviceName.data();
  budget->pipeline_cache_uuid = pipeline_cache_uuid;
  budget->heap_capacities = heap_capacities;
  budget->physical_heap_sizes = heap_capacities;
  budget->driver_capacities = heap_capacities;
  budget->observed_allocation_ceilings = heap_capacities;
  registry[device_index] = budget;
  return budget;
}
} // namespace

// Retains exact query identities and bounded deferred reservations. The mutex
// protects both capacity and the inactive-slot free list through settlement.
struct VulkanRuntime::TimingState {
  // Static device authorities can release their runtimes after the inventory's
  // static owner. Each live timing state keeps the inventory available.
  std::shared_ptr<TimingInventory> inventory = timing_inventory();

  struct QuerySlot {
    std::uint64_t generation = 0;
    std::size_t next_free = 0;
    bool in_use = false;
    VulkanTimestampQueryIdentity identity;
  };

  TimingState(std::size_t query_pairs, std::size_t aggregate_capacity)
      : query_slots(query_pairs), aggregates(aggregate_capacity) {
    for (std::size_t index = 0; index < query_slots.size(); ++index)
      query_slots[index].next_free = index + 1;
  }

  // Bind one free physical index without searching capacity; callers retain
  // the mutex and decide whether admission consumes a deferred reservation.
  bool
  claim_query_locked(std::size_t &slot_index, std::uint64_t &generation,
                     const VulkanTimestampQueryIdentity &identity) noexcept {
    if (free_query == query_slots.size())
      return false;
    auto &slot = query_slots[free_query];
    if (slot.generation == std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("Vulkan timestamp query generation overflow");
    slot_index = free_query;
    free_query = slot.next_free;
    slot.in_use = true;
    slot.identity = identity;
    generation = ++slot.generation;
    ++live_queries;
    return true;
  }

  // Return only the exact retired identity to the physical free list. Its
  // generation survives reuse, and a deferred capacity claim is owned
  // separately.
  void
  release_query_locked(std::size_t slot_index, std::uint64_t generation,
                       const VulkanTimestampQueryIdentity &identity) noexcept {
    if (slot_index >= query_slots.size())
      process_fatal_invariant("Vulkan timestamp query slot out of range");
    auto &slot = query_slots[slot_index];
    if (!slot.in_use || slot.generation != generation ||
        slot.identity != identity)
      process_fatal_invariant("Vulkan timestamp query retirement identity");
    slot.in_use = false;
    slot.identity = {};
    slot.next_free = free_query;
    free_query = slot_index;
    --live_queries;
  }

  std::mutex mutex;
  std::vector<QuerySlot> query_slots;
  std::size_t free_query = 0;
  std::size_t live_queries = 0;
  std::size_t deferred_query_reservations = 0;
  vk::UniqueQueryPool query_pool;
  std::uint64_t next_command_generation = 1;
  std::uint64_t next_device_operation_sequence = 1;
  VulkanTimingAggregateOwner aggregates;
};

// Diagnostic-only queue-tail command buffers are disjoint from production
// recording lanes. A slot is reused only after a covering fence has retired
// its submit; its query pool and command buffer then remain cached.
struct VulkanRuntime::SubmissionTailState {
  struct Slot {
    vk::UniqueCommandBuffer head_command;
    vk::UniqueCommandBuffer command;
    vk::UniqueQueryPool query;
    vk::UniqueDeviceMemory readback_memory;
    vk::UniqueBuffer readback;
    const std::uint64_t *mapped_readback = nullptr;
    std::uint64_t sequence = 0;
    VulkanDiagnosticClockCalibration calibration;
  };
  vk::UniqueCommandPool pool;
  std::vector<Slot> slots;
};

struct VulkanRuntime::ComputePipelineCacheState {
  struct Key {
    VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
    std::uint32_t revision = 0;
    std::uint32_t variant = 0;
    std::vector<std::uint32_t> storage_buffer_descriptor_counts;
    std::uint32_t fixed_storage_descriptors = 0;
    std::uint32_t push_constant_bytes = 0;
    std::uint32_t compiled_kernel_parameter = 0;
    std::vector<VulkanComputeSpecializationConstant> specialization_constants;

    bool operator==(const Key &) const noexcept = default;

    bool operator<(const Key &other) const noexcept {
      return std::tie(kernel, revision, variant,
                      storage_buffer_descriptor_counts,
                      fixed_storage_descriptors, push_constant_bytes,
                      compiled_kernel_parameter, specialization_constants) <
             std::tie(other.kernel, other.revision, other.variant,
                      other.storage_buffer_descriptor_counts,
                      other.fixed_storage_descriptors,
                      other.push_constant_bytes,
                      other.compiled_kernel_parameter,
                      other.specialization_constants);
    }
  };

  mutable std::mutex mutex;
  // Cache lookup/publication is separate from per-key driver construction.
  using Result = std::shared_ptr<const VulkanComputePipelineResources>;
  std::map<Key, Result> values;
  KeyedFirstUse<Key, Result> first_use;
};

struct VulkanFenceLease::Slot {
  vk::UniqueFence fence;
  Slot *next_free = nullptr;
  bool in_use = false;
  const char *acquired_file = nullptr;
  std::uint_least32_t acquired_line = 0;
};

struct VulkanRuntime::FencePoolState {
  std::mutex mutex;
  std::vector<std::unique_ptr<VulkanFenceLease::Slot>> slots;
  // Keep a prepared-but-unused operation from pinning a physical driver
  // fence that a submitted operation could otherwise reuse.
  VulkanFenceLease::Slot *free_head = nullptr;
  VulkanFenceLease::Slot *free_empty_head = nullptr;
};

struct VulkanCommandBufferLease::Slot {
  enum class State { Available, Leased, Pending };
  vk::UniqueCommandBuffer command;
  vk::CommandBuffer handle;
  VulkanCommandBufferKind kind = VulkanCommandBufferKind::Primary;
  Slot *next_free = nullptr;
  State state = State::Available;
  // A published query-free compute secondary is immutable while shared. Each
  // covering submission owns one use; lookup pins alone are not pending uses.
  bool simultaneous_compute = false;
  std::size_t pending_uses = 0;
};

// Owns one Vulkan command pool and every buffer allocated from it.  The lane
// mutex is the sole host-synchronization authority for pool and buffer access.
class VulkanCommandPoolLane final
    : public std::enable_shared_from_this<VulkanCommandPoolLane> {
public:
  VulkanCommandPoolLane(vk::Device device, std::uint32_t queue_family)
      : device_(device),
        pool_(device_.createCommandPoolUnique(vk::CommandPoolCreateInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            queue_family))) {}

  ~VulkanCommandPoolLane() {
    for (const auto &slot : slots_)
      if (slot->state != VulkanCommandBufferLease::Slot::State::Available)
        process_fatal_invariant("Vulkan command-pool lane destruction");
  }

  VulkanCommandBufferLease
  acquire(const std::shared_ptr<VulkanRuntime> &runtime,
          VulkanCommandBufferKind kind) {
    std::lock_guard lock(mutex_);
    auto *&free_head = kind == VulkanCommandBufferKind::Primary
                           ? primary_free_head_
                           : secondary_free_head_;
    auto *slot = free_head;
    if (slot)
      return claim_reusable_locked(runtime, kind, free_head);
    {
      auto owned = std::make_unique<VulkanCommandBufferLease::Slot>();
      const auto level = kind == VulkanCommandBufferKind::Primary
                             ? vk::CommandBufferLevel::ePrimary
                             : vk::CommandBufferLevel::eSecondary;
      auto commands = device_.allocateCommandBuffersUnique(
          vk::CommandBufferAllocateInfo(*pool_, level, 1));
      owned->command = std::move(commands.front());
      owned->handle = *owned->command;
      owned->kind = kind;
      slot = owned.get();
      slots_.push_back(std::move(owned));
      runtime->instrumentation().vulkan_command_buffer_creation_count.fetch_add(
          1, std::memory_order_relaxed);
    }
    slot->state = VulkanCommandBufferLease::Slot::State::Leased;
    runtime->instrumentation().prepared_command_buffer_count.fetch_add(
        1, std::memory_order_relaxed);
    return VulkanCommandBufferLease(runtime, shared_from_this(), slot);
  }

private:
  // Claims the free-list head while the exact parent-pool mutex is retained.
  VulkanCommandBufferLease
  claim_reusable_locked(const std::shared_ptr<VulkanRuntime> &runtime,
                        VulkanCommandBufferKind kind,
                        VulkanCommandBufferLease::Slot *&free_head) {
    auto *slot = free_head;
    if (slot->state != VulkanCommandBufferLease::Slot::State::Available ||
        !slot->command || !slot->handle || slot->kind != kind)
      throw std::logic_error("Vulkan command-buffer lane free list is invalid");
    // Retirement already returned this command to the initial state.
    free_head = slot->next_free;
    slot->next_free = nullptr;
    slot->state = VulkanCommandBufferLease::Slot::State::Leased;
    runtime->instrumentation().vulkan_command_buffer_reuse_count.fetch_add(
        1, std::memory_order_relaxed);
    runtime->instrumentation().prepared_command_buffer_count.fetch_add(
        1, std::memory_order_relaxed);
    return VulkanCommandBufferLease(runtime, shared_from_this(), slot);
  }

  void release(VulkanCommandBufferLease::Slot *slot) noexcept {
    if (!slot)
      process_fatal_invariant("Vulkan command-buffer null release");
    std::lock_guard lock(mutex_);
    if (slot->state != VulkanCommandBufferLease::Slot::State::Leased ||
        slot->next_free)
      process_fatal_invariant("Vulkan command-buffer release state");
    // No recording or submitted reader owns this lease now. Release the
    // driver's command-local allocations before caching the empty handle;
    // otherwise idle lanes retain binding tables until their next use and
    // can exhaust a device-wide driver pool. Live retained commands remain
    // leased and never enter here. The parent-pool lock serializes this reset;
    // its driver cost scales with the retired command's resource inventory.
    try {
      slot->handle.reset(vk::CommandBufferResetFlagBits::eReleaseResources);
    } catch (...) {
      process_fatal_current_exception("Vulkan command-buffer retirement reset", {});
    }
    slot->state = VulkanCommandBufferLease::Slot::State::Available;
    slot->simultaneous_compute = false;
    auto *&free_head = slot->kind == VulkanCommandBufferKind::Primary
                           ? primary_free_head_
                           : secondary_free_head_;
    slot->next_free = free_head;
    free_head = slot;
  }

  vk::Device device_;
  vk::UniqueCommandPool pool_;
  mutable std::mutex mutex_;
  std::vector<std::unique_ptr<VulkanCommandBufferLease::Slot>> slots_;
  VulkanCommandBufferLease::Slot *primary_free_head_ = nullptr;
  VulkanCommandBufferLease::Slot *secondary_free_head_ = nullptr;

  friend class VulkanCommandBufferLease;
  friend class VulkanCommandPoolLaneAccess;
  friend class VulkanRuntime;
};

// Owns one descriptor pool/set pair because resetting or updating a shared
// pool while another recorded command retains its set would violate Vulkan's
// host-synchronization and lifetime rules.
struct VulkanDescriptorSetLease::Slot {
  std::uintptr_t layout_identity = 0;
  std::uint32_t storage_buffer_descriptors = 0;
  std::vector<std::uint32_t> storage_buffer_descriptor_counts;
  vk::UniqueDescriptorPool pool;
  vk::UniqueDescriptorSet set;
  // Stable slot-owned arrays are allocated at acquisition, never at execution.
  std::vector<vk::DescriptorBufferInfo> infos;
  // Retains the exact settled device bindings. A later exclusive lease may
  // reuse them only after comparing every buffer handle, offset, and range.
  std::vector<vk::DescriptorBufferInfo> written_infos;
  // Allocation identities prevent raw-handle reuse from masquerading as the
  // same live buffer after the prior generation releases its storage owner.
  std::vector<std::uint64_t> identities;
  std::vector<std::uint64_t> written_identities;
  std::vector<vk::WriteDescriptorSet> writes;
  bool bindings_prepared = false;
  bool bindings_written = false;
  bool device_bindings_valid = false;
  std::uint64_t written_binding_generation = 0;
  std::uint64_t sequence_identity = 0;
  std::size_t sequence_ordinal = 0;
  Slot *next_free = nullptr;
  bool in_use = false;
  const char *acquired_file = nullptr;
  std::uint_least32_t acquired_line = 0;
};

// Reuses settled descriptor sets only for the exact layout and descriptor
// count with which their private pools were created.
struct VulkanRuntime::DescriptorSetPoolState {
  using UniformKey = std::pair<std::uintptr_t, std::uint32_t>;
  using ArrayKey = std::pair<std::uintptr_t, std::vector<std::uint32_t>>;
  struct Sequence {
    std::optional<std::size_t> length;
    std::uint64_t generation = 1;
    bool replaceable = false;
  };

  std::mutex mutex;
  std::vector<std::unique_ptr<VulkanDescriptorSetLease::Slot>> slots;
  std::map<UniformKey, VulkanDescriptorSetLease::Slot *> uniform_free_heads;
  std::map<ArrayKey, VulkanDescriptorSetLease::Slot *> array_free_heads;
  std::map<std::pair<std::uint64_t, std::size_t>,
           VulkanDescriptorSetLease::Slot *>
      sequence_slots;
  std::map<std::uint64_t, Sequence> sequences;
  std::uint64_t next_sequence_identity = 1;

  void release_sequence_slot(VulkanDescriptorSetLease::Slot *slot) noexcept {
    if (!slot || slot->in_use || slot->next_free || !slot->sequence_identity ||
        !slot->pool || !slot->set)
      process_fatal_invariant("Vulkan descriptor sequence slot release");
    slot->sequence_identity = 0;
    slot->sequence_ordinal = 0;
    VulkanDescriptorSetLease::Slot **head = nullptr;
    if (slot->storage_buffer_descriptor_counts.empty()) {
      const UniformKey key{slot->layout_identity,
                           slot->storage_buffer_descriptors};
      const auto found = uniform_free_heads.find(key);
      if (found == uniform_free_heads.end())
        process_fatal_invariant("Vulkan sequence uniform free owner");
      head = &found->second;
    } else {
      const ArrayKey key{slot->layout_identity,
                         slot->storage_buffer_descriptor_counts};
      const auto found = array_free_heads.find(key);
      if (found == array_free_heads.end())
        process_fatal_invariant("Vulkan sequence array free owner");
      head = &found->second;
    }
    slot->next_free = *head;
    *head = slot;
  }

  void advance_sequence(std::uint64_t identity) noexcept {
    const auto found = sequences.find(identity);
    if (found == sequences.end() ||
        found->second.generation == std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("Vulkan descriptor sequence generation");
    ++found->second.generation;
  }

  // Claims the descriptor topology previously assigned to this stable graph
  // ordinal. A topology change after the sequence freezes would make an old
  // command graph address the wrong descriptor contract, so it is fatal.
  VulkanDescriptorSetLease::Slot *
  claim_sequence(const std::pair<std::uint64_t, std::size_t> &sequence_key,
                 std::uintptr_t layout_identity, std::uint32_t descriptor_count,
                 std::span<const std::uint32_t> binding_counts,
                 VulkanInstrumentationCounters &instrumentation) {
    const auto found = sequence_slots.find(sequence_key);
    if (found == sequence_slots.end())
      return nullptr;
    auto *slot = found->second;
    if (!slot || slot->in_use || slot->next_free ||
        slot->sequence_identity != sequence_key.first ||
        slot->sequence_ordinal != sequence_key.second || !slot->pool ||
        !slot->set)
      descriptor_sequence_topology_fault(
          sequence_key.first, sequence_key.second, slot && slot->in_use,
          slot && slot->next_free, layout_identity,
          slot ? slot->layout_identity : 0, descriptor_count,
          slot ? slot->storage_buffer_descriptors : 0, binding_counts.size(),
          slot ? slot->storage_buffer_descriptor_counts.size() : 0);
    if (slot->layout_identity != layout_identity ||
        slot->storage_buffer_descriptors != descriptor_count ||
        !std::ranges::equal(slot->storage_buffer_descriptor_counts,
                            binding_counts)) {
      const auto policy = sequences.find(sequence_key.first);
      if (policy == sequences.end() || !policy->second.replaceable)
        descriptor_sequence_topology_fault(
            sequence_key.first, sequence_key.second, false, false,
            layout_identity, slot->layout_identity, descriptor_count,
            slot->storage_buffer_descriptors, binding_counts.size(),
            slot->storage_buffer_descriptor_counts.size());
      release_sequence_slot(slot);
      sequence_slots.erase(found);
      advance_sequence(sequence_key.first);
      return nullptr;
    }
    instrumentation.vulkan_descriptor_set_reuse_count.fetch_add(
        1, std::memory_order_relaxed);
    instrumentation.vulkan_descriptor_sequence_reuse_count.fetch_add(
        1, std::memory_order_relaxed);
    return slot;
  }

  // Transfers a generic free-list claim into sequence ownership. The slot is
  // restored to its original free list if the map insertion itself fails.
  void bind_sequence(const std::pair<std::uint64_t, std::size_t> &sequence_key,
                     VulkanDescriptorSetLease::Slot *slot,
                     VulkanDescriptorSetLease::Slot *&free_head) {
    try {
      const auto [unused, inserted] =
          sequence_slots.emplace(sequence_key, slot);
      if (!inserted)
        throw std::logic_error("Vulkan descriptor sequence slot is duplicated");
      slot->sequence_identity = sequence_key.first;
      slot->sequence_ordinal = sequence_key.second;
    } catch (...) {
      slot->next_free = free_head;
      free_head = slot;
      throw;
    }
  }
};

// Owns the bias-less descriptor scalar without retaining the runtime through a
// VulkanDeviceBuffer self-cycle.
struct VulkanRuntime::NeutralZeroState {
  std::mutex mutex;
  VulkanDeviceLocalAllocationCharge device_local_charge;
  VulkanAllocationObservation allocation_observation;
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  std::uint64_t storage_identity = 0;
  vk::DeviceAddress device_address = 0;
};

VulkanFenceLease::VulkanFenceLease(std::shared_ptr<VulkanRuntime> runtime,
                                   Slot *slot) noexcept
    : runtime_(std::move(runtime)), slot_(slot) {}

VulkanFenceLease::VulkanFenceLease(VulkanFenceLease &&other) noexcept
    : runtime_(std::move(other.runtime_)),
      slot_(std::exchange(other.slot_, nullptr)) {}

VulkanFenceLease &
VulkanFenceLease::operator=(VulkanFenceLease &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::move(other.runtime_);
    slot_ = std::exchange(other.slot_, nullptr);
  }
  return *this;
}

VulkanFenceLease::~VulkanFenceLease() { release(); }

VulkanFenceLease::operator bool() const noexcept {
  return runtime_ && slot_;
}

vk::Fence VulkanFenceLease::operator*() const noexcept {
  if (!*this || !slot_->fence)
    process_fatal_invariant("Vulkan fence handle");
  return *slot_->fence;
}

void VulkanFenceLease::release() noexcept {
  if (!runtime_) {
    if (slot_)
      process_fatal_invariant("Vulkan fence empty release");
    return;
  }
  runtime_->release_fence(slot_);
  slot_ = nullptr;
  runtime_.reset();
}

VulkanCommandBufferLease::VulkanCommandBufferLease(
    std::shared_ptr<VulkanRuntime> runtime,
    std::shared_ptr<VulkanCommandPoolLane> lane, Slot *slot) noexcept
    : runtime_(std::move(runtime)), lane_(std::move(lane)), slot_(slot) {}

VulkanCommandBufferLease::VulkanCommandBufferLease(
    VulkanCommandBufferLease &&other) noexcept
    : runtime_(std::move(other.runtime_)), lane_(std::move(other.lane_)),
      slot_(std::exchange(other.slot_, nullptr)),
      kernel_queries_(std::move(other.kernel_queries_)),
      first_kernel_query_(other.first_kernel_query_),
      kernel_query_count_(other.kernel_query_count_) {}

VulkanCommandBufferLease &
VulkanCommandBufferLease::operator=(VulkanCommandBufferLease &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::move(other.runtime_);
    lane_ = std::move(other.lane_);
    slot_ = std::exchange(other.slot_, nullptr);
    kernel_queries_ = std::move(other.kernel_queries_);
    first_kernel_query_ = other.first_kernel_query_;
    kernel_query_count_ = other.kernel_query_count_;
  }
  return *this;
}

VulkanCommandBufferLease::~VulkanCommandBufferLease() { release(); }

VulkanCommandBufferLease::operator bool() const noexcept {
  return runtime_ && lane_ && slot_ && slot_->command && slot_->handle;
}

VulkanCommandPoolLaneAccess
VulkanCommandBufferLease::acquire_host_access() const {
  if (!*this)
    throw std::logic_error("Vulkan command-buffer lease is invalid");
  return VulkanCommandPoolLaneAccess(lane_, slot_);
}

vk::CommandBuffer VulkanCommandBufferLease::submission_handle() const noexcept {
  if (!*this)
    process_fatal_invariant("Vulkan command-buffer submission handle");
  std::lock_guard lock(lane_->mutex_);
  if (slot_->state != Slot::State::Leased &&
      !(slot_->state == Slot::State::Pending && slot_->simultaneous_compute &&
        !kernel_queries_))
    process_fatal_invariant("Vulkan command-buffer submission state");
  return slot_->handle;
}

VulkanCommandBufferKind VulkanCommandBufferLease::kind() const noexcept {
  if (!*this)
    process_fatal_invariant("Vulkan command-buffer kind");
  return slot_->kind;
}

void VulkanCommandBufferLease::retain_kernel_queries(
    std::shared_ptr<VulkanRetainedKernelQueries> queries,
    std::size_t first, std::size_t count) {
  if (!*this || (!queries && (first || count)) ||
      (queries && (first > queries->size() ||
                   count > queries->size() - first)))
    process_fatal_invariant("Vulkan command-buffer query range");
  std::shared_ptr<VulkanRetainedKernelQueries> previous_queries;
  {
    // O(1) owner/range exchange. Destroy the old query pool outside the lane.
    std::lock_guard lock(lane_->mutex_);
    if (slot_->state != Slot::State::Leased)
      process_fatal_invariant("Vulkan command-buffer query binding state");
    previous_queries = std::move(kernel_queries_);
    kernel_queries_ = count ? std::move(queries) : nullptr;
    first_kernel_query_ = first;
    kernel_query_count_ = count;
  }
}

void VulkanCommandBufferLease::mark_submitted() noexcept {
  if (!*this)
    process_fatal_invariant("Vulkan command-buffer submit identity");
  std::lock_guard lock(lane_->mutex_);
  if (slot_->state != Slot::State::Leased &&
      !(slot_->state == Slot::State::Pending && slot_->simultaneous_compute &&
        !kernel_queries_)) {
    std::fprintf(stderr,
                 "Vulkan command-buffer invalid submit: kind=%u state=%u slot=%p\n",
                 static_cast<unsigned>(slot_->kind),
                 static_cast<unsigned>(slot_->state),
                 static_cast<void *>(slot_));
    process_fatal_invariant("Vulkan command-buffer submit state");
  }
  if (slot_->pending_uses == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("Vulkan command-buffer pending use overflow");
  ++slot_->pending_uses;
  slot_->state = Slot::State::Pending;
}

void VulkanCommandBufferLease::mark_settled() noexcept {
  if (!*this)
    process_fatal_invariant("Vulkan command-buffer settle identity");
  std::unique_lock lock(lane_->mutex_);
  if (slot_->state != Slot::State::Pending || !slot_->pending_uses)
    process_fatal_invariant("Vulkan command-buffer settle state");
  // Keep host reuse closed until readback finishes, but do not hold the pool
  // lane during query readback and aggregate locking. The GPU fence is already
  // complete; this adds no device wait and leaves unrelated commands usable.
  if (kernel_queries_) {
    lock.unlock();
    try {
      kernel_queries_->accumulate_after_completion(first_kernel_query_,
                                                    kernel_query_count_);
    } catch (...) {
      process_fatal_invariant("Vulkan command-buffer query completion");
    }
    lock.lock();
    if (slot_->state != Slot::State::Pending)
      process_fatal_invariant("Vulkan command-buffer query settlement state");
  }
  if (--slot_->pending_uses == 0)
    slot_->state = Slot::State::Leased;
}

void VulkanCommandBufferLease::publish_simultaneous_compute_recording() noexcept {
  if (!*this)
    process_fatal_invariant("Vulkan cached compute recording identity");
  // O(1). Publication follows completed host recording and query binding. The
  // cache publishes only secondary bodies already begun with simultaneous use.
  std::lock_guard lock(lane_->mutex_);
  if (slot_->kind != VulkanCommandBufferKind::Secondary ||
      slot_->state != Slot::State::Leased || slot_->pending_uses)
    process_fatal_invariant("Vulkan cached compute recording publication");
  slot_->simultaneous_compute = true;
}

bool VulkanCommandBufferLease::simultaneous_compute_recording_available() const noexcept {
  if (!*this)
    return false;
  std::lock_guard lock(lane_->mutex_); // O(1), no driver call or GPU wait.
  return slot_->simultaneous_compute && !kernel_queries_;
}

void VulkanCommandBufferLease::release() noexcept {
  if (!runtime_) {
    if (lane_ || slot_)
      process_fatal_invariant("Vulkan command-buffer empty release");
    return;
  }
  if (!lane_)
    process_fatal_invariant("Vulkan command-buffer release lane");
  lane_->release(slot_);
  slot_ = nullptr;
  kernel_queries_.reset();
  first_kernel_query_ = kernel_query_count_ = 0;
  lane_.reset();
  runtime_.reset();
}

VulkanCommandPoolLaneAccess::VulkanCommandPoolLaneAccess(
    std::shared_ptr<VulkanCommandPoolLane> lane,
    VulkanCommandBufferLease::Slot *slot)
    : lane_(std::move(lane)), slot_(slot), lock_(lane_->mutex_) {
  if (slot_ && slot_->state != VulkanCommandBufferLease::Slot::State::Leased)
    throw std::logic_error("Vulkan command buffer is not host-accessible");
  // Existing retained recorders obtain host access only after proving unique
  // lease ownership. A new recording must be published again before sharing.
  if (slot_)
    slot_->simultaneous_compute = false;
}

VulkanCommandPoolLaneAccess::~VulkanCommandPoolLaneAccess() {
  if (!lock_.owns_lock() || !recording_started_host_nanoseconds_ ||
      execution_diagnostic_capture_epoch() != recording_capture_epoch_)
    return;
  const auto ended = execution_diagnostic_now_nanoseconds();
  // O(1) clock/epoch work while the pool lane is held. Publish only after
  // releasing it: the diagnostic aggregate mutex must not nest under the
  // pool mutex. Recording the body itself has its caller's command count.
  lock_.unlock();
  record_execution_diagnostic_host_recording_interval(
      {ExecutionDiagnosticRecordingKind::Primary,
       recording_started_host_nanoseconds_, ended},
      recording_capture_epoch_);
}

VulkanCommandPoolLaneScope::VulkanCommandPoolLaneScope(
    std::shared_ptr<VulkanRuntime> runtime,
    std::shared_ptr<VulkanCommandPoolLane> lane)
    : runtime_(std::move(runtime)), lane_(std::move(lane)) {
  if (!runtime_ || !lane_ || pinned_command_pool_runtime ||
      pinned_command_pool_lane)
    throw std::logic_error("Vulkan cohort command-pool lane scope is invalid");
  pinned_command_pool_runtime = runtime_.get();
  pinned_command_pool_lane = lane_.get();
}

VulkanCommandPoolLaneScope::~VulkanCommandPoolLaneScope() { release(); }

void VulkanCommandPoolLaneScope::release() noexcept {
  if (!runtime_)
    return;
  if (pinned_command_pool_runtime != runtime_.get() ||
      pinned_command_pool_lane != lane_.get())
    process_fatal_invariant("Vulkan runtime invariant");
  pinned_command_pool_lane = nullptr;
  pinned_command_pool_runtime = nullptr;
  lane_.reset();
  runtime_.reset();
}

VulkanDescriptorSetSequence::VulkanDescriptorSetSequence(
    std::shared_ptr<VulkanRuntime> runtime, std::uint64_t identity) noexcept
    : runtime_(std::move(runtime)), identity_(identity) {}

VulkanDescriptorSetSequence::VulkanDescriptorSetSequence(
    VulkanDescriptorSetSequence &&other) noexcept
    : runtime_(std::move(other.runtime_)),
      identity_(std::exchange(other.identity_, 0)) {}

VulkanDescriptorSetSequence &VulkanDescriptorSetSequence::operator=(
    VulkanDescriptorSetSequence &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::move(other.runtime_);
    identity_ = std::exchange(other.identity_, 0);
  }
  return *this;
}

VulkanDescriptorSetSequence::~VulkanDescriptorSetSequence() { release(); }

VulkanDescriptorSetSequence::operator bool() const noexcept {
  return runtime_ && identity_ != 0;
}

VulkanDescriptorSetSequenceScope VulkanDescriptorSetSequence::pin() const {
  if (!*this)
    throw std::logic_error("Vulkan descriptor sequence is absent");
  return VulkanDescriptorSetSequenceScope(runtime_, identity_);
}

VulkanDescriptorSetSequenceScope
VulkanDescriptorSetSequence::pin_if(bool enabled) const {
  if (!enabled)
    return VulkanDescriptorSetSequenceScope({}, 0);
  return pin();
}

std::uint64_t VulkanDescriptorSetSequence::generation() const noexcept {
  return *this ? runtime_->descriptor_set_sequence_generation(identity_) : 0;
}

void VulkanDescriptorSetSequence::release() noexcept {
  if (!runtime_) {
    if (identity_)
      process_fatal_invariant("Vulkan descriptor sequence owner");
    return;
  }
  runtime_->release_descriptor_set_sequence(identity_);
  identity_ = 0;
  runtime_.reset();
}

VulkanDescriptorSetSequenceScope::VulkanDescriptorSetSequenceScope(
    std::shared_ptr<VulkanRuntime> runtime, std::uint64_t identity)
    : runtime_(std::move(runtime)), identity_(identity) {
  if (!runtime_ && identity_ == 0)
    return;
  if (!runtime_ || identity_ == 0 || pinned_descriptor_sequence_runtime ||
      pinned_descriptor_sequence_identity || pinned_descriptor_sequence_ordinal)
    throw std::logic_error("Vulkan descriptor sequence scope is invalid");
  uncaught_exceptions_ = std::uncaught_exceptions();
  pinned_descriptor_sequence_runtime = runtime_.get();
  pinned_descriptor_sequence_identity = identity_;
}

VulkanDescriptorSetSequenceScope::~VulkanDescriptorSetSequenceScope() {
  release();
}

void VulkanDescriptorSetSequenceScope::release() noexcept {
  if (!runtime_)
    return;
  if (pinned_descriptor_sequence_runtime != runtime_.get() ||
      pinned_descriptor_sequence_identity != identity_) {
    const std::array context{
        ProcessFatalContextValue{"sequence", identity_},
        ProcessFatalContextValue{"pinned_sequence",
                                 pinned_descriptor_sequence_identity},
        ProcessFatalContextValue{"runtime_match",
                                 pinned_descriptor_sequence_runtime ==
                                     runtime_.get()}};
    process_fatal_invariant_with_context("Vulkan descriptor sequence scope",
                                         context);
  }
  // An initiating preparation exception owns failure reporting. Clear the
  // thread pin while unwinding without freezing a partial topology or masking
  // that exception with a secondary sequence-length fatal.
  const bool unwinding = std::uncaught_exceptions() > uncaught_exceptions_;
  if (!unwinding)
    runtime_->finish_descriptor_set_sequence(
        identity_, pinned_descriptor_sequence_ordinal);
  pinned_descriptor_sequence_ordinal = 0;
  pinned_descriptor_sequence_identity = 0;
  pinned_descriptor_sequence_runtime = nullptr;
  identity_ = 0;
  runtime_.reset();
}

vk::CommandPool VulkanCommandPoolLaneAccess::command_pool() const noexcept {
  if (!lane_ || !lock_.owns_lock())
    process_fatal_invariant("Vulkan command-pool access");
  return *lane_->pool_;
}

vk::CommandBuffer VulkanCommandPoolLaneAccess::command_buffer() const noexcept {
  if (!lane_ || !lock_.owns_lock() || !slot_ ||
      slot_->state != VulkanCommandBufferLease::Slot::State::Leased)
    process_fatal_invariant("Vulkan command-buffer host access");
  return slot_->handle;
}

void VulkanCommandPoolLaneAccess::reset_command_buffer() const {
  const auto command = command_buffer();
  if (slot_->kind == VulkanCommandBufferKind::Primary &&
      !recording_started_host_nanoseconds_) {
    const auto epoch = execution_diagnostic_capture_epoch();
    if (epoch) {
      recording_capture_epoch_ = epoch;
      recording_started_host_nanoseconds_ =
          execution_diagnostic_now_nanoseconds();
    }
  }
  command.reset({});
}

VulkanDescriptorSetLease::VulkanDescriptorSetLease(
    std::shared_ptr<VulkanRuntime> runtime, Slot *slot) noexcept
    : runtime_(std::move(runtime)), slot_(slot) {}

VulkanDescriptorSetLease::VulkanDescriptorSetLease(
    VulkanDescriptorSetLease &&other) noexcept
    : runtime_(std::move(other.runtime_)),
      slot_(std::exchange(other.slot_, nullptr)),
      sealed_buffers_(std::move(other.sealed_buffers_)),
      sealed_(std::exchange(other.sealed_, false)) {}

VulkanDescriptorSetLease &
VulkanDescriptorSetLease::operator=(VulkanDescriptorSetLease &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::move(other.runtime_);
    slot_ = std::exchange(other.slot_, nullptr);
    sealed_buffers_ = std::move(other.sealed_buffers_);
    sealed_ = std::exchange(other.sealed_, false);
  }
  return *this;
}

VulkanDescriptorSetLease::~VulkanDescriptorSetLease() { release(); }

VulkanDescriptorSetLease::operator bool() const noexcept {
  return runtime_ && slot_ && slot_->pool && slot_->set;
}

vk::DescriptorSet VulkanDescriptorSetLease::operator*() const noexcept {
  if (!*this)
    process_fatal_invariant("Vulkan runtime invariant");
  return *slot_->set;
}

// Retained physical owners keep their lease rather than reacquiring a busy
// sequence slot. Preserve that slot's graph ordinal through the same sequence
// authority; this does not authorize reuse of pending GPU bindings.
bool VulkanDescriptorSetLease::consume_pinned_sequence_ordinal() const {
  if (!*this)
    return false;
  if (pinned_descriptor_sequence_runtime &&
      pinned_descriptor_sequence_runtime != runtime_.get())
    throw std::logic_error(
        "Vulkan retained descriptor sequence runtime mismatch");
  if (!pinned_descriptor_sequence_runtime)
    return true;
  std::lock_guard lock(runtime_->descriptor_set_pool_state_->mutex);
  if (!slot_->in_use || slot_->next_free)
    throw std::logic_error("Vulkan retained descriptor lease is not held");
  if (slot_->sequence_identity != pinned_descriptor_sequence_identity ||
      slot_->sequence_ordinal != pinned_descriptor_sequence_ordinal)
    return false;
  ++pinned_descriptor_sequence_ordinal;
  runtime_->instrumentation().vulkan_descriptor_set_reuse_count.fetch_add(
      1, std::memory_order_relaxed);
  runtime_->instrumentation().vulkan_descriptor_sequence_reuse_count.fetch_add(
      1, std::memory_order_relaxed);
  return true;
}

// Copies validated buffer ranges while their physical set is already reserved.
void VulkanDescriptorSetLease::prepare_storage_buffers(
    std::span<const vk::DescriptorBufferInfo> infos,
    std::span<const std::uint64_t> storage_identities) {
  if (sealed_)
    process_fatal_invariant("fixed Vulkan descriptor preparation");
  if (!*this || infos.size() != slot_->infos.size() ||
      storage_identities.size() != infos.size() ||
      std::any_of(storage_identities.begin(), storage_identities.end(),
                  [](std::uint64_t identity) { return identity == 0; }))
    throw std::logic_error("Vulkan prepared descriptor count mismatch");
  std::copy(infos.begin(), infos.end(), slot_->infos.begin());
  std::copy(storage_identities.begin(), storage_identities.end(),
            slot_->identities.begin());
  slot_->bindings_prepared = true;
  slot_->bindings_written =
      slot_->device_bindings_valid &&
      slot_->identities == slot_->written_identities &&
      std::equal(slot_->infos.begin(), slot_->infos.end(),
                 slot_->written_infos.begin(), slot_->written_infos.end(),
                 same_descriptor_buffer_binding);
}

// Physical batching replaces selected ranges before any pending shader use.
void VulkanDescriptorSetLease::replace_storage_buffer(
    std::size_t index, vk::DescriptorBufferInfo info,
    std::uint64_t storage_identity) {
  if (sealed_)
    process_fatal_invariant("fixed Vulkan descriptor replacement");
  if (!*this || !slot_->bindings_prepared ||
      index >= slot_->infos.size() ||
      storage_identity == 0)
    throw std::logic_error("Vulkan prepared descriptor index mismatch");
  slot_->infos[index] = info;
  slot_->identities[index] = storage_identity;
  slot_->bindings_written =
      slot_->device_bindings_valid &&
      slot_->identities == slot_->written_identities &&
      std::equal(slot_->infos.begin(), slot_->infos.end(),
                 slot_->written_infos.begin(), slot_->written_infos.end(),
                 same_descriptor_buffer_binding);
}

// No set or host array is acquired here. Replay reuses the already-written set.
void VulkanDescriptorSetLease::write_prepared_storage_buffers() {
  if (!*this || !slot_->bindings_prepared)
    throw std::logic_error("Vulkan descriptor bindings were not prepared");
  if (slot_->bindings_written)
    return;
  if (sealed_)
    process_fatal_invariant("fixed Vulkan descriptor bindings changed");
  if (slot_->written_binding_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("Vulkan descriptor binding generation overflow");
  runtime_->device().updateDescriptorSets(slot_->writes, {});
  ++slot_->written_binding_generation;
  std::copy(slot_->infos.begin(), slot_->infos.end(),
            slot_->written_infos.begin());
  std::copy(slot_->identities.begin(), slot_->identities.end(),
            slot_->written_identities.begin());
  slot_->device_bindings_valid = true;
  slot_->bindings_written = true;
  runtime_->instrumentation().prepared_descriptor_update_count.fetch_add(
      1, std::memory_order_relaxed);
}

void VulkanDescriptorSetLease::seal_prepared_storage_buffers(
    std::span<const VulkanDeviceBuffer> buffers) {
  if (!*this || sealed_ || !slot_->bindings_prepared ||
      !slot_->bindings_written || buffers.size() != slot_->infos.size())
    throw std::logic_error("fixed Vulkan descriptor setup is incomplete");
  const auto &limits = runtime_->capability_snapshot();
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const auto &owner = buffers[i];
    const auto &info = slot_->infos[i];
    const auto physical_size = physical_buffer_size(owner.size(), owner.usage());
    const auto available = info.offset < physical_size
                               ? physical_size - info.offset
                               : vk::DeviceSize{0};
    const auto bound = info.range == VK_WHOLE_SIZE ? available : info.range;
    if (!owner.is_valid() || owner.runtime() != runtime_ ||
        owner.storage_identity() != slot_->identities[i] ||
        info.buffer != owner.buffer() || info.offset >= physical_size ||
        !bound || bound > available ||
        bound > limits.single_storage_buffer_limit() ||
        info.offset %
            std::max<std::uint64_t>(
                1, limits.min_storage_buffer_offset_alignment) ||
        !(owner.usage() & vk::BufferUsageFlagBits::eStorageBuffer))
      throw std::invalid_argument(
          "fixed Vulkan descriptor has no valid physical owner");
  }
  // Take all ownership before sealing. A fixed set remains pinned and its
  // existing pool slot cannot be reacquired while any cached command uses it.
  std::vector<VulkanDeviceBuffer> retained(buffers.begin(), buffers.end());
  sealed_buffers_ = std::move(retained);
  sealed_ = true;
}

std::uint64_t
VulkanDescriptorSetLease::written_binding_generation() const noexcept {
  return *this ? slot_->written_binding_generation : 0;
}

bool VulkanDescriptorSetLease::prepared_storage_buffers_match_device_bindings()
    const noexcept {
  return *this && slot_->bindings_prepared && slot_->bindings_written;
}

std::span<const vk::DescriptorBufferInfo>
VulkanDescriptorSetLease::prepared_storage_buffers() const noexcept {
  return *this && slot_->bindings_prepared
             ? std::span<const vk::DescriptorBufferInfo>(slot_->infos)
             : std::span<const vk::DescriptorBufferInfo>{};
}

void VulkanDescriptorSetLease::release() noexcept {
  if (!runtime_) {
    if (slot_)
      process_fatal_invariant("Vulkan runtime invariant");
    return;
  }
  runtime_->release_descriptor_set(slot_);
  slot_ = nullptr;
  sealed_ = false;
  sealed_buffers_.clear();
  runtime_.reset();
}

// --- VulkanDeviceBuffer ---

// The physical-device budget mutex owns mutable credit. Buffer charges retain
// it after request retirement so a live allocation never becomes free early.
struct VulkanFutureDeviceAllocationState {
  std::uint64_t remaining_bytes = 0;
  std::uint64_t original_bytes = 0;
  std::uint32_t heap_index = 0;
  bool active = true;
};

// The shared buffer implementation owns this pre-allocation charge until its
// Vulkan memory is released, even if a request drops its page table earlier.
VulkanDeviceLocalAllocationCharge::
    ~VulkanDeviceLocalAllocationCharge() noexcept {
  release_captured_allocation(capture_state.lock(), bytes, heap_index,
                              runtime != nullptr);
  if (runtime) {
    runtime->release_device_local_buffer_allocation(bytes, heap_index,
                                                    future_state);
  }
}

VulkanAllocationObservation::~VulkanAllocationObservation() noexcept {
  if (runtime)
    runtime->release_allocation_observation(row, heap, bytes);
}

// The trace mutex protects an O(log S) update for S allocation sites.
// Periodic reporting scans sites/heaps and can block in the driver or log sink.
void VulkanRuntime::observe_allocation(VulkanAllocationObservation &observation,
                                       std::uint64_t bytes,
                                       std::uint32_t memory_type,
                                       vulformer::SourceLocation origin) noexcept {
  auto *state = allocation_trace_state_.get();
  if (!state)
    return;
  std::lock_guard lock(state->mutex);
  if (!state->active)
    return;
  try {
    const auto heap = memory_type_heap_indices_[memory_type];
    const auto size_class = std::bit_width(bytes) - 1;
    const VulkanAllocationTraceState::Key key{origin.file_name(),
                                              origin.function_name(),
                                              origin.line(),
                                              memory_type,
                                              heap,
                                              size_class};
    auto found = state->indices.find(key);
    std::size_t row_index = 0;
    if (found != state->indices.end()) {
      row_index = found->second;
    } else if (state->rows.size() <= VulkanAllocationTraceState::kMaxSiteRows) {
      row_index = state->rows.size();
      state->rows.push_back(
          {.file = origin.file_name(),
           .function = origin.function_name(),
           .line = origin.line(),
           .memory_type = memory_type,
           .heap = heap,
           .size_class_log2 = static_cast<std::uint32_t>(size_class)});
      try {
        state->indices.emplace(key, row_index);
      } catch (...) {
        state->rows.pop_back();
        throw;
      }
    } else {
      state->truncated = true;
    }
    auto &row = state->rows[row_index];
    ++row.allocations;
    row.allocated_bytes += bytes;
    row.live_bytes += bytes;
    row.peak_live_bytes = std::max(row.peak_live_bytes, row.live_bytes);
    ++state->allocations;
    state->allocated_bytes += bytes;
    ++state->live_allocations;
    state->peak_live_allocations =
        std::max(state->peak_live_allocations, state->live_allocations);
    state->live_bytes += bytes;
    state->peak_live_bytes =
        std::max(state->peak_live_bytes, state->live_bytes);
    state->live_by_heap[heap] += bytes;
    state->peak_by_heap[heap] =
        std::max(state->peak_by_heap[heap], state->live_by_heap[heap]);
    observation.runtime = this;
    observation.row = row_index;
    observation.heap = heap;
    observation.bytes = bytes;
    if (state->allocations % 1024 == 0) {
      emit_diagnostic_printf(
          "VMEM trace: runtime=%llu allocations=%llu releases=%llu "
          "live_count=%llu peak_count=%llu live=%llu peak=%llu "
          "rows=%zu max_memory_allocations=%u\n",
          static_cast<unsigned long long>(runtime_identity_),
          static_cast<unsigned long long>(state->allocations),
          static_cast<unsigned long long>(state->releases),
          static_cast<unsigned long long>(state->live_allocations),
          static_cast<unsigned long long>(state->peak_live_allocations),
          static_cast<unsigned long long>(state->live_bytes),
          static_cast<unsigned long long>(state->peak_live_bytes),
          state->rows.size(), capability_snapshot_.max_memory_allocation_count);
      if (memory_budget_query_) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 properties{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
        memory_budget_query_(static_cast<VkPhysicalDevice>(physical_device_),
                             &properties);
        std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> traced_by_heap{};
        for (const auto &entry : state->rows)
          if (entry.heap < VK_MAX_MEMORY_HEAPS)
            traced_by_heap[entry.heap] += entry.live_bytes;
        for (std::uint32_t heap = 0;
             heap < properties.memoryProperties.memoryHeapCount; ++heap) {
          emit_diagnostic_printf(
                       "VMEM budget: runtime=%llu heap=%u "
                       "driver_budget=%llu driver_usage=%llu "
                       "first_party_live=%llu\n",
                       static_cast<unsigned long long>(runtime_identity_), heap,
                       static_cast<unsigned long long>(budget.heapBudget[heap]),
                       static_cast<unsigned long long>(budget.heapUsage[heap]),
                       static_cast<unsigned long long>(traced_by_heap[heap]));
        }
      }
      for (const auto &entry : state->rows) {
        if (entry.allocations < 64)
          continue;
        emit_diagnostic_printf(
                     "VMEM site: %s:%u type=%u heap=%u size_log2=%u "
                     "allocations=%llu releases=%llu live=%llu peak=%llu\n",
                     allocation_trace_source_name(entry.file), entry.line,
                     entry.memory_type,
                     entry.heap, entry.size_class_log2,
                     static_cast<unsigned long long>(entry.allocations),
                     static_cast<unsigned long long>(entry.releases),
                     static_cast<unsigned long long>(entry.live_bytes),
                     static_cast<unsigned long long>(entry.peak_live_bytes));
      }
    }
  } catch (...) {
    // A diagnostic allocation must never turn a valid serving allocation into
    // a failure. A partial trace is marked incomplete in its snapshot.
    state->active = false;
  }
}

void VulkanRuntime::release_allocation_observation(
    std::size_t row, std::uint32_t heap, std::uint64_t bytes) noexcept {
  auto *state = allocation_trace_state_.get();
  if (!state)
    return;
  std::lock_guard lock(state->mutex);
  if (row >= state->rows.size() || heap >= VK_MAX_MEMORY_HEAPS ||
      state->rows[row].live_bytes < bytes ||
      state->live_by_heap[heap] < bytes || state->live_bytes < bytes ||
      !state->live_allocations)
    process_fatal_invariant("VMEM allocation observation underflow");
  ++state->rows[row].releases;
  state->rows[row].live_bytes -= bytes;
  state->live_by_heap[heap] -= bytes;
  ++state->releases;
  --state->live_allocations;
  state->live_bytes -= bytes;
}

VulkanAllocationTraceSnapshot VulkanRuntime::allocation_trace_snapshot() const {
  VulkanAllocationTraceSnapshot snapshot;
  const auto *state = allocation_trace_state_.get();
  if (!state)
    return snapshot;
  std::lock_guard lock(state->mutex);
  snapshot.enabled = true;
  snapshot.complete = state->active && !state->truncated;
  snapshot.allocations = state->allocations;
  snapshot.releases = state->releases;
  snapshot.allocated_bytes = state->allocated_bytes;
  snapshot.live_allocations = state->live_allocations;
  snapshot.peak_live_allocations = state->peak_live_allocations;
  snapshot.live_bytes = state->live_bytes;
  snapshot.peak_live_bytes = state->peak_live_bytes;
  snapshot.live_by_heap = state->live_by_heap;
  snapshot.peak_by_heap = state->peak_by_heap;
  snapshot.rows = state->rows;
  return snapshot;
}

VulkanRequestHeapCapacityCapture::VulkanRequestHeapCapacityCapture(
    std::shared_ptr<VulkanRuntime> runtime,
    std::shared_ptr<VulkanRequestHeapCapacityCaptureState> state) noexcept
    : runtime_(std::move(runtime)), state_(std::move(state)) {}

VulkanRequestHeapCapacityCapture::VulkanRequestHeapCapacityCapture(
    VulkanRequestHeapCapacityCapture &&other) noexcept
    : runtime_(std::move(other.runtime_)), state_(std::move(other.state_)) {}

VulkanRequestHeapCapacityCapture &VulkanRequestHeapCapacityCapture::operator=(
    VulkanRequestHeapCapacityCapture &&other) noexcept {
  if (this != &other) {
    abandon();
    runtime_ = std::move(other.runtime_);
    state_ = std::move(other.state_);
  }
  return *this;
}

VulkanRequestHeapCapacityCapture::~VulkanRequestHeapCapacityCapture() noexcept {
  abandon();
}

void VulkanRequestHeapCapacityCapture::abandon() noexcept {
  if (!state_)
    return;
  if (state_->thread != std::this_thread::get_id() ||
      active_request_capacity_capture.get() != state_.get())
    process_fatal_invariant("Vulkan capacity capture thread ownership");
  {
    std::lock_guard lock(state_->mutex);
    state_->active = false;
  }
  active_request_capacity_capture.reset();
  state_.reset();
  runtime_.reset();
}

VulkanRequestHeapCapacityBaseline VulkanRequestHeapCapacityCapture::finish() {
  if (!runtime_ || !state_ || state_->thread != std::this_thread::get_id() ||
      active_request_capacity_capture.get() != state_.get())
    throw std::logic_error("Vulkan capacity capture is not active");
  VulkanRequestHeapCapacityBaseline baseline;
  {
    std::lock_guard lock(state_->mutex);
    if (!state_->active)
      throw std::logic_error("Vulkan capacity capture already finished");
    baseline.capture_state_ = state_;
    baseline.physical_budget_ = runtime_->physical_budget_;
    baseline.retained_by_heap_ = state_->retained_by_heap;
    baseline.capacity_by_heap_ = state_->capacity_by_heap;
    state_->active = false;
  }
  active_request_capacity_capture.reset();
  state_.reset();
  runtime_.reset();
  return baseline;
}

VulkanFutureDeviceAllocationReservation::
    VulkanFutureDeviceAllocationReservation(
        std::shared_ptr<VulkanRuntime> runtime, std::uint64_t bytes) noexcept
    : runtime_(std::move(runtime)), bytes_(bytes) {}

VulkanFutureDeviceAllocationReservation::
    VulkanFutureDeviceAllocationReservation(
        VulkanFutureDeviceAllocationReservation &&other) noexcept
    : runtime_(std::move(other.runtime_)), state_(std::move(other.state_)),
      bytes_(std::exchange(other.bytes_, 0)) {}

VulkanFutureDeviceAllocationReservation &
VulkanFutureDeviceAllocationReservation::operator=(
    VulkanFutureDeviceAllocationReservation &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::move(other.runtime_);
    state_ = std::move(other.state_);
    bytes_ = std::exchange(other.bytes_, 0);
  }
  return *this;
}

VulkanFutureDeviceAllocationReservation::
    ~VulkanFutureDeviceAllocationReservation() noexcept {
  release();
}

std::uint32_t
VulkanFutureDeviceAllocationReservation::heap_index() const noexcept {
  return state_ ? state_->heap_index : VK_MAX_MEMORY_HEAPS;
}

void VulkanFutureDeviceAllocationReservation::shrink_to(
    std::uint64_t bytes) noexcept {
  if (!runtime_ || !state_ || !state_->active || bytes > bytes_ ||
      state_->remaining_bytes != bytes_)
    process_fatal_invariant("Vulkan future reservation shrink invalid");
  if (bytes == bytes_)
    return;
  std::lock_guard lock(runtime_->physical_budget_->mutex);
  const auto released = bytes_ - bytes;
  if (state_->heap_index >= VK_MAX_MEMORY_HEAPS)
    process_fatal_invariant("Vulkan future reservation shrink heap invalid");
  const auto reserved = runtime_->device_local_future_reserved_bytes_.load(
      std::memory_order_relaxed);
  auto &physical_reserved =
      runtime_->physical_budget_->future_by_heap[state_->heap_index];
  if (reserved < released || physical_reserved < released)
    process_fatal_invariant("Vulkan future reservation shrink underflow");
  physical_reserved -= released;
  runtime_->physical_budget_->publish_charge_locked(state_->heap_index);
  runtime_->device_local_future_reserved_bytes_.store(
      reserved - released, std::memory_order_release);
  state_->remaining_bytes = bytes;
  state_->original_bytes = bytes;
  bytes_ = bytes;
  runtime_->physical_budget_->notify_progress_locked();
  if (bytes)
    return;
  state_->active = false;
  state_.reset();
  runtime_.reset();
}

void VulkanFutureDeviceAllocationReservation::release() noexcept {
  if (!runtime_)
    return;
  runtime_->release_device_local_future_reservation(state_);
  state_.reset();
  runtime_.reset();
  bytes_ = 0;
}

bool VulkanFutureDeviceAllocationReservation::try_resize_to(
    std::uint64_t bytes) {
  if (!runtime_ || !state_ || !bytes)
    throw std::invalid_argument("invalid Vulkan future reservation resize");
  std::lock_guard lock(runtime_->physical_budget_->mutex);
  if (!state_->active || state_->remaining_bytes > bytes_)
    process_fatal_invariant("Vulkan future reservation resize state invalid");
  const auto heap = state_->heap_index;
  const auto live = bytes_ - state_->remaining_bytes;
  const auto target = std::max(bytes, live);
  auto &physical = runtime_->physical_budget_->future_by_heap[heap];
  const auto local = runtime_->device_local_future_reserved_bytes_.load(
      std::memory_order_relaxed);
  if (target > bytes_) {
    const auto additional = target - bytes_;
    if (!vulkan_device_local_future_fits(
            runtime_->physical_budget_->live_by_heap[heap], physical,
            additional, runtime_->physical_budget_->allocation_capacity(heap)))
      return false;
    const auto next_local = checked::try_add(local, additional);
    if (!next_local)
      throw std::overflow_error("Vulkan future reservation resize overflows");
    physical += additional;
    runtime_->device_local_future_reserved_bytes_.store(
        next_local.value(), std::memory_order_release);
  } else {
    const auto released = bytes_ - target;
    if (physical < released || local < released)
      process_fatal_invariant("Vulkan future reservation resize underflow");
    physical -= released;
    runtime_->device_local_future_reserved_bytes_.store(
        local - released, std::memory_order_release);
  }
  const bool released_capacity = target < bytes_;
  bytes_ = target;
  state_->original_bytes = target;
  state_->remaining_bytes = target - live;
  runtime_->physical_budget_->publish_charge_locked(heap);
  if (released_capacity)
    runtime_->physical_budget_->notify_progress_locked();
  return true;
}

bool vulkan_device_local_future_fits(
    std::uint64_t live_bytes, std::uint64_t reserved_future_bytes,
    std::uint64_t incoming_future_bytes,
    std::uint64_t selected_heap_capacity_bytes) noexcept {
  const auto current = checked::try_add(live_bytes, reserved_future_bytes);
  const auto required =
      current ? checked::try_add(current.value(), incoming_future_bytes)
              : checked::Result<std::uint64_t>::failure();
  return required && required.value() <= selected_heap_capacity_bytes;
}

bool VulkanRequestHeapCapacityBaseline::includes(
    const VulkanDeviceBuffer &buffer) const noexcept {
  return capture_state_ && buffer.impl_ &&
         buffer.impl_->device_local_charge.capture_state.lock() ==
             capture_state_;
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanRequestHeapCapacityBaseline::live_device_local_bytes() const {
  if (!capture_state_)
    return {};
  std::lock_guard lock(capture_state_->mutex);
  return capture_state_->live_device_local_by_heap;
}

bool VulkanRequestHeapCapacityBaseline::intrinsically_fits(
    std::uint32_t heap_index, std::uint64_t retained_request_bytes,
    std::uint64_t incoming_request_bytes) const noexcept {
  if (heap_index >= VK_MAX_MEMORY_HEAPS || !capacity_by_heap_[heap_index])
    return false;
  auto capacity = capacity_by_heap_[heap_index];
  if (const auto budget = physical_budget_.lock()) {
    std::lock_guard lock(budget->mutex);
    capacity = std::min(capacity, budget->allocation_capacity(heap_index));
  }
  const auto with_retained =
      checked::try_add(retained_by_heap_[heap_index], retained_request_bytes);
  const auto required =
      with_retained
          ? checked::try_add(with_retained.value(), incoming_request_bytes)
          : checked::Result<std::uint64_t>::failure();
  return required && required.value() <= capacity;
}

namespace {
// Immutable physical metadata shared by discovery and pre-device admission.
// The initialized runtime later selects the actual buffer memory-type heap.
std::uint64_t largest_device_local_heap_capacity(
    const vk::PhysicalDeviceMemoryProperties &memory) noexcept {
  std::uint64_t bytes = 0;
  for (std::uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap)
    if (memory.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
      bytes = std::max<std::uint64_t>(bytes, memory.memoryHeaps[heap].size);
  return bytes;
}
} // namespace

std::uint64_t vulkan_memory_type_heap_capacity(
    const vk::PhysicalDeviceMemoryProperties &memory,
    std::uint32_t memory_type) {
  if (memory_type >= memory.memoryTypeCount)
    throw std::invalid_argument(
        "Vulkan memory type is outside device inventory");
  const auto heap = memory.memoryTypes[memory_type].heapIndex;
  if (heap >= memory.memoryHeapCount || !memory.memoryHeaps[heap].size)
    throw std::invalid_argument(
        "Vulkan memory heap is outside device inventory");
  return memory.memoryHeaps[heap].size;
}

// This observation names the exact heap used by GPU KV, request arenas, and
// resident attention summaries, not the sum of all device-local heaps.
std::uint64_t VulkanRuntime::selected_device_local_heap_live_bytes() const {
  std::lock_guard lock(physical_budget_->mutex);
  if (selected_device_local_heap_index_ >= VK_MAX_MEMORY_HEAPS)
    throw std::logic_error("Vulkan selected device-local heap is unavailable");
  return physical_budget_->live_by_heap[selected_device_local_heap_index_];
}

void VulkanRuntime::set_selected_device_local_heap_ceiling_mib(
    std::int64_t mib) {
  if (!mib)
    return;
  std::lock_guard lock(physical_budget_->mutex);
  const auto heap = selected_device_local_heap_index_;
  if (heap >= VK_MAX_MEMORY_HEAPS)
    throw std::invalid_argument("Vulkan selected heap is unavailable");
  const auto magnitude = mib < 0 ? std::uint64_t{0} -
                                       static_cast<std::uint64_t>(mib)
                                 : static_cast<std::uint64_t>(mib);
  const auto amount = checked::try_multiply(magnitude,
                                            std::uint64_t{1024 * 1024});
  const auto physical = physical_budget_->physical_heap_sizes[heap];
  refresh_memory_budget_locked();
  const auto allocatable = std::min(
      physical, memory_budget_query_ ? physical_budget_->driver_budgets[heap]
                                     : physical);
  if (!amount || !physical ||
      (mib < 0 && amount.value() >= allocatable))
    throw std::invalid_argument("VRAM limit exceeds the available GPU heap");
  const auto hard_ceiling = mib < 0 ? physical_budget_->heap_capacities[heap]
                                    : amount.value();
  const auto margin = mib < 0 ? amount.value() : 0;
  const auto raw_capacity =
      std::min({hard_ceiling, physical_budget_->observed_allocation_ceilings[heap],
                physical_budget_->driver_capacities[heap]});
  const auto bytes = raw_capacity > margin ? raw_capacity - margin : 0;
  if (physical_budget_.use_count() != 1 || heap >= VK_MAX_MEMORY_HEAPS ||
      !bytes || hard_ceiling > physical_budget_->heap_capacities[heap] ||
      physical_budget_->live_by_heap[heap] > bytes ||
      physical_budget_->future_by_heap[heap] >
          bytes - physical_budget_->live_by_heap[heap])
    throw std::invalid_argument(
        "VRAM ceiling must fit the loaded model and existing GPU claims");
  if (mib > 0) {
    memory_heap_capacities_[heap] = hard_ceiling;
    physical_budget_->heap_capacities[heap] = hard_ceiling;
  }
  physical_budget_->driver_margins[heap] = margin;
  // An explicit user ceiling supersedes any earlier deferred default.
  physical_budget_->deferred_default_submission_headroom[heap].store(
      false, std::memory_order_release);
  physical_budget_->notify_progress_locked();
}

void VulkanRuntime::defer_default_selected_heap_submission_headroom() noexcept {
  // Construction validates this selected heap before exposing the runtime.
  physical_budget_->deferred_default_submission_headroom[
      selected_device_local_heap_index_].store(true, std::memory_order_release);
}

void VulkanRuntime::apply_deferred_default_selected_heap_submission_headroom() {
  const auto heap = selected_device_local_heap_index_;
  auto &pending = physical_budget_->deferred_default_submission_headroom[heap];
  if (!pending.load(std::memory_order_acquire))
    return;
  // O(H) driver budget refresh for the fixed Vulkan heap inventory; no GPU
  // completion wait. Compute and apply against the same shared live/future
  // claims under their budget lock, including other contexts on this device.
  std::lock_guard lock(physical_budget_->mutex);
  if (!pending.exchange(false, std::memory_order_acq_rel))
    return;
  refresh_memory_budget_locked();
  constexpr std::uint64_t mib = 1024 * 1024;
  const auto margin = physical_budget_->default_submission_headroom_mib(
                          heap, memory_budget_query_) * mib;
  // A later auto service must never relax a reserve still used by another
  // context. Explicit overrides use their unchanged isolated-context setter.
  physical_budget_->driver_margins[heap] =
      std::max(physical_budget_->driver_margins[heap], margin);
  physical_budget_->notify_progress_locked();
}

std::uint64_t VulkanRuntime::selected_heap_submission_headroom_mib() const {
  std::lock_guard lock(physical_budget_->mutex);
  const auto heap = selected_device_local_heap_index_;
  if (heap >= VK_MAX_MEMORY_HEAPS)
    throw std::logic_error("Vulkan selected heap is unavailable");
  return physical_budget_->driver_margins[heap] / (1024 * 1024);
}

std::uint64_t VulkanRuntime::additional_selected_heap_submission_headroom_bytes(
    std::uint64_t unclaimed_bytes) const {
  // O(1) cached policy read. Only an unapplied default can reduce the
  // hypothetical remainder. Explicit margins are already in its budget.
  std::lock_guard lock(physical_budget_->mutex);
  const auto heap = selected_device_local_heap_index_;
  if (!physical_budget_->deferred_default_submission_headroom[heap].load(
          std::memory_order_acquire))
    return 0;
  const auto physical = physical_budget_->physical_heap_sizes[heap];
  const auto reported =
      memory_budget_query_ ? physical_budget_->driver_budgets[heap] : physical;
  constexpr std::uint64_t mib = 1024 * 1024;
  const auto projected = vulkan_default_submission_headroom_mib(
                             physical, reported, unclaimed_bytes) * mib;
  const auto applied = physical_budget_->driver_margins[heap];
  return projected > applied ? projected - applied : 0;
}

void VulkanRuntime::test_only_set_heap_capacity(std::uint32_t heap,
                                                std::uint64_t bytes) {
  std::lock_guard lock(physical_budget_->mutex);
  if (physical_budget_.use_count() != 1 || heap >= VK_MAX_MEMORY_HEAPS ||
      !memory_heap_capacities_[heap] || !bytes ||
      physical_budget_->live_by_heap[heap] > bytes ||
      physical_budget_->future_by_heap[heap] >
          bytes - physical_budget_->live_by_heap[heap])
    throw std::invalid_argument("invalid isolated Vulkan heap test ceiling");
  memory_heap_capacities_[heap] = bytes;
  physical_budget_->heap_capacities[heap] = bytes;
  physical_budget_->notify_progress_locked();
}

std::uint64_t vulkan_tracked_heap_budget(std::uint64_t tracked_live,
                                         std::uint64_t driver_budget,
                                         std::uint64_t driver_usage) noexcept {
  const auto untracked =
      driver_usage > tracked_live ? driver_usage - tracked_live : 0;
  return driver_budget > untracked ? driver_budget - untracked : 0;
}

std::uint64_t vulkan_default_submission_headroom_mib(
    std::uint64_t physical_heap_bytes, std::uint64_t reported_budget_bytes,
    std::uint64_t currently_unclaimed_bytes) noexcept {
  constexpr std::uint64_t mib = 1024 * 1024;
  const auto allocatable =
      std::min(physical_heap_bytes, reported_budget_bytes);
  return std::min({std::uint64_t{512}, allocatable / (16 * mib),
                   currently_unclaimed_bytes / (2 * mib)});
}

// The extension reports process usage, including driver-owned allocations.
// Remove only that untracked usage from the advisory budget. Never count our
// own physical buffers twice or let this estimate relax the caller's hard cap.
// The caller owns physical_budget_->mutex across this one Vulkan query and the
// bounded heap scan. Level-three bootstrap records use the existing managed
// sink (nested log-store locking/I/O); that sink cannot reenter allocation or
// this budget owner. No extra lock, polling or native callback is introduced.
void VulkanRuntime::refresh_memory_budget_locked() const {
  if (!memory_budget_query_)
    return;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 properties{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
  startup_vulkan_call("vkGetPhysicalDeviceMemoryProperties2.budget", place_.device_id,
      runtime_identity_, 0, [&] {
        memory_budget_query_(static_cast<VkPhysicalDevice>(physical_device_), &properties);
      });
  for (std::size_t heap = 0; heap < properties.memoryProperties.memoryHeapCount;
       ++heap) {
    const auto tracked = physical_budget_->live_by_heap[heap];
    const auto usage = budget.heapUsage[heap];
    const auto capacity =
        vulkan_tracked_heap_budget(tracked, budget.heapBudget[heap], usage);
    physical_budget_->driver_budgets[heap] = budget.heapBudget[heap];
    physical_budget_->driver_usage[heap] = usage;
    physical_budget_->driver_capacities[heap] = capacity;
  }
}

// Resolve the immutable allocation address after memory binding. The buffer
// owner retains it; callers do not repeat driver queries during invocation.
vk::DeviceAddress VulkanRuntime::query_buffer_device_address(vk::Buffer buffer) const {
  const VkBufferDeviceAddressInfo info{
      VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr,
      static_cast<VkBuffer>(buffer)};
  const auto address = buffer_device_address_query_(
      static_cast<VkDevice>(*device_), &info);
  if (!address)
    throw std::runtime_error("Vulkan storage buffer has no device address");
  return address;
}

vk::UniqueDeviceMemory
VulkanRuntime::allocate_buffer_memory(vk::DeviceSize bytes,
                                      std::uint32_t memory_type,
                                      vk::BufferUsageFlags usage) {
  try {
    vk::MemoryAllocateFlagsInfo flags(vk::MemoryAllocateFlagBits::eDeviceAddress);
    vk::MemoryAllocateInfo allocation(bytes, memory_type);
    if (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress)
      allocation.pNext = &flags;
    auto memory = startup_vulkan_call("vkAllocateMemory", place_.device_id,
        runtime_identity_, bytes, [&] { return device_->allocateMemoryUnique(allocation); });
    instrumentation_.vulkan_memory_allocation_count.fetch_add(
        1, std::memory_order_relaxed);
    return memory;
  } catch (const vk::OutOfDeviceMemoryError &) {
    const auto heap = memory_type_heap_indices_[memory_type];
    std::array<std::uint64_t, 6> charge;
    {
      std::lock_guard lock(physical_budget_->mutex);
      refresh_memory_budget_locked();
      // This allocation's speculative live charge is still present. Remember
      // the live occupancy before the rejected allocation as a conservative
      // ceiling. Future credit has no physical backing: including it here
      // would overestimate the observed limit and allow repeated driver OOM.
      // A refreshed advisory estimate must not immediately undo this limit.
      const auto occupied = physical_budget_->live_by_heap[heap];
      if (occupied >= bytes)
        physical_budget_->observed_allocation_ceilings[heap] =
            std::min(physical_budget_->observed_allocation_ceilings[heap],
                     occupied - bytes);
      physical_budget_->notify_progress_locked();
      charge = {physical_budget_->live_by_heap[heap],
                physical_budget_->future_by_heap[heap],
                physical_budget_->heap_capacities[heap],
                physical_budget_->driver_budgets[heap],
                physical_budget_->driver_usage[heap],
                physical_budget_->capacity(heap)};
    }
    emit_diagnostic_printf(
                 "Vulkan driver allocation failed: device=%s heap=%u type=%u "
                 "bytes=%llu usage=0x%x live=%llu future=%llu cap=%llu "
                 "driver_budget=%llu driver_usage=%llu effective_cap=%llu\n",
                 physical_device_name().data(), heap, memory_type,
                 static_cast<unsigned long long>(bytes),
                 static_cast<unsigned>(static_cast<VkBufferUsageFlags>(usage)),
                 static_cast<unsigned long long>(charge[0]),
                 static_cast<unsigned long long>(charge[1]),
                 static_cast<unsigned long long>(charge[2]),
                 static_cast<unsigned long long>(charge[3]),
                 static_cast<unsigned long long>(charge[4]),
                 static_cast<unsigned long long>(charge[5]));
    throw;
  }
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanRuntime::available_device_heap_bytes() const {
  std::lock_guard lock(physical_budget_->mutex);
  refresh_memory_budget_locked();
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> available{};
  for (std::size_t heap = 0; heap < available.size(); ++heap) {
    const auto capacity = physical_budget_->capacity(heap);
    const auto live = physical_budget_->live_by_heap[heap];
    const auto future = physical_budget_->future_by_heap[heap];
    if (live <= capacity && future <= capacity - live)
      available[heap] = capacity - live - future;
  }
  return available;
}

VulkanHeapBudgetSnapshot VulkanRuntime::heap_budget_snapshot() const {
  // O(H) heap metadata plus the explicit advisory driver budget refresh.
  // H is the Vulkan heap limit. This legacy path can acquire the driver lock.
  std::lock_guard lock(physical_budget_->mutex);
  refresh_memory_budget_locked();
  return heap_budget_snapshot_locked();
}

std::optional<VulkanHeapBudgetSnapshot>
VulkanRuntime::try_cached_heap_budget_snapshot() const {
  // O(H) cached heap metadata. This path performs no driver calls or waits.
  std::unique_lock lock(physical_budget_->mutex, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  return heap_budget_snapshot_locked();
}

std::uint64_t VulkanRuntime::selected_heap_charge_bytes() const noexcept {
  return physical_budget_->published_charge[selected_device_local_heap_index_]
      .load(std::memory_order_acquire);
}

VulkanHeapBudgetSnapshot VulkanRuntime::heap_budget_snapshot_locked() const noexcept {
  VulkanHeapBudgetSnapshot result;
  result.driver_budget_available = memory_budget_query_ != nullptr;
  result.driver_budget = physical_budget_->driver_budgets;
  result.driver_usage = physical_budget_->driver_usage;
  result.first_party_live = physical_budget_->live_by_heap;
  result.first_party_reserved = physical_budget_->future_by_heap;
  for (std::size_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap)
    result.effective_capacity[heap] = physical_budget_->capacity(heap);
  return result;
}

std::uint64_t VulkanRuntime::allocation_progress_generation() const {
  std::lock_guard lock(physical_budget_->mutex);
  return physical_budget_->progress_generation;
}
void VulkanRuntime::notify_allocation_progress() noexcept {
  std::lock_guard lock(physical_budget_->mutex);
  physical_budget_->notify_progress_locked();
}
void VulkanRuntime::wait_for_allocation_progress(std::uint64_t observed) const {
  std::unique_lock lock(physical_budget_->mutex);
  physical_budget_->progress.wait(
      lock, [&] { return physical_budget_->progress_generation != observed; });
}

void VulkanRuntime::wait_for_device_heap_capacity(
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &required,
    const std::function<bool()> &cancelled) const {
  std::unique_lock lock(physical_budget_->mutex);
  for (std::size_t heap = 0; heap < required.size(); ++heap)
    if (required[heap] > physical_budget_->allocation_capacity(heap))
      throw std::length_error(
          "Vulkan allocation cannot fit its empty configured heap");
  const auto ready = [&] {
    if (cancelled && cancelled())
      return true;
    for (std::size_t heap = 0; heap < required.size(); ++heap)
      if (required[heap] &&
          !vulkan_device_local_future_fits(
              physical_budget_->live_by_heap[heap],
              physical_budget_->future_by_heap[heap], required[heap],
              physical_budget_->allocation_capacity(heap)))
        return false;
    return true;
  };
  if (ready())
    return;
  if (physical_budget_->capacity_waiters++ == 0)
    physical_budget_->first_waiting_capacity = required;
  const auto live = physical_budget_->live_by_heap;
  const auto future = physical_budget_->future_by_heap;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> capacity{};
  for (std::size_t heap = 0; heap < capacity.size(); ++heap)
    capacity[heap] = physical_budget_->allocation_capacity(heap);
  const auto waiters = physical_budget_->capacity_waiters;
  physical_budget_->progress.notify_all();
  // Report an actual capacity wait once, outside the allocation ledger lock.
  // A missing matching completion distinguishes a persistent wait from slow
  // transfer/CPU attention without a polling thread or a timeout policy.
  lock.unlock();
  for (std::size_t heap = 0; heap < required.size(); ++heap)
    if (required[heap])
      std::fprintf(stderr,
                   "Vulformer Vulkan capacity wait: runtime=%llu heap=%zu "
                   "required=%llu live=%llu future=%llu capacity=%llu "
                   "waiters=%zu\n",
                   static_cast<unsigned long long>(runtime_identity_), heap,
                   static_cast<unsigned long long>(required[heap]),
                   static_cast<unsigned long long>(live[heap]),
                   static_cast<unsigned long long>(future[heap]),
                   static_cast<unsigned long long>(capacity[heap]), waiters);
  lock.lock();
  physical_budget_->progress.wait(lock, ready);
  --physical_budget_->capacity_waiters;
  const bool was_cancelled = cancelled && cancelled();
  lock.unlock();
  std::fprintf(stderr,
               "Vulformer Vulkan capacity wait ended: runtime=%llu cancelled=%d\n",
               static_cast<unsigned long long>(runtime_identity_),
               static_cast<int>(was_cancelled));
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanRuntime::test_only_wait_for_allocation_wait() const {
  std::unique_lock lock(physical_budget_->mutex);
  physical_budget_->progress.wait(
      lock, [&] { return physical_budget_->capacity_waiters != 0; });
  return physical_budget_->first_waiting_capacity;
}

VulkanRequestHeapCapacityCapture
VulkanRuntime::begin_request_heap_capacity_capture() {
  if (active_request_capacity_capture)
    throw std::logic_error("nested Vulkan capacity capture is invalid");
  auto retained_runtime = shared_from_this();
  auto state = std::make_shared<VulkanRequestHeapCapacityCaptureState>();
  state->runtime = this;
  state->thread = std::this_thread::get_id();
  state->capacity_by_heap = memory_heap_capacities_;
  active_request_capacity_capture = state;
  return VulkanRequestHeapCapacityCapture(std::move(retained_runtime),
                                          std::move(state));
}

VulkanRequestHeapCapacityBaseline
VulkanRuntime::empty_request_heap_capacity_baseline() const {
  VulkanRequestHeapCapacityBaseline baseline;
  baseline.physical_budget_ = physical_budget_;
  baseline.capacity_by_heap_ = memory_heap_capacities_;
  return baseline;
}

// Live and prospective claims share one physical-device serialization point.
std::optional<VulkanFutureDeviceAllocationReservation>
VulkanRuntime::try_reserve_device_local_future_bytes(std::uint64_t bytes) {
  return try_reserve_device_local_future_bytes(
      bytes, selected_device_local_heap_index_);
}

std::optional<VulkanFutureDeviceAllocationReservation>
VulkanRuntime::try_reserve_device_local_future_bytes(std::uint64_t bytes,
                                                     std::uint32_t heap_index) {
  if (!bytes)
    throw std::invalid_argument("Vulkan future device reservation is zero");
  std::lock_guard lock(physical_budget_->mutex);
  if (heap_index >= VK_MAX_MEMORY_HEAPS || !memory_heap_capacities_[heap_index])
    throw std::invalid_argument("Vulkan future device heap is unavailable");
  const auto live = physical_budget_->live_by_heap[heap_index];
  const auto physical_reserved = physical_budget_->future_by_heap[heap_index];
  const auto local_reserved =
      device_local_future_reserved_bytes_.load(std::memory_order_relaxed);
  if (!vulkan_device_local_future_fits(
          live, physical_reserved, bytes,
          physical_budget_->allocation_capacity(heap_index)))
    return std::nullopt;
  const auto next_local = checked::try_add(local_reserved, bytes);
  if (!next_local)
    throw std::overflow_error("Vulkan runtime future reservation overflows");
  auto state = std::make_shared<VulkanFutureDeviceAllocationState>();
  state->remaining_bytes = bytes;
  state->original_bytes = bytes;
  state->heap_index = heap_index;
  auto reservation =
      VulkanFutureDeviceAllocationReservation(shared_from_this(), bytes);
  reservation.state_ = std::move(state);
  physical_budget_->future_by_heap[heap_index] = physical_reserved + bytes;
  physical_budget_->publish_charge_locked(heap_index);
  device_local_future_reserved_bytes_.store(next_local.value(),
                                            std::memory_order_release);
  return reservation;
}

// Release once after the last request owner no longer needs future workspace.
void VulkanRuntime::release_device_local_future_reservation(
    const std::shared_ptr<VulkanFutureDeviceAllocationState> &state) noexcept {
  std::lock_guard lock(physical_budget_->mutex);
  if (!state || !state->active)
    process_fatal_invariant("Vulkan future device reservation state invalid");
  const auto reserved =
      device_local_future_reserved_bytes_.load(std::memory_order_relaxed);
  if (state->heap_index >= VK_MAX_MEMORY_HEAPS)
    process_fatal_invariant("Vulkan future device reservation heap invalid");
  auto &physical_reserved = physical_budget_->future_by_heap[state->heap_index];
  if (reserved < state->remaining_bytes ||
      physical_reserved < state->remaining_bytes)
    process_fatal_invariant("Vulkan future device reservation underflow");
  physical_reserved -= state->remaining_bytes;
  physical_budget_->publish_charge_locked(state->heap_index);
  device_local_future_reserved_bytes_.store(reserved - state->remaining_bytes,
                                            std::memory_order_release);
  state->remaining_bytes = 0;
  state->active = false;
  physical_budget_->notify_progress_locked();
}

// A reserved allocation exchanges credit for a live charge under one lock;
// an unrelated allocation must fit without spending another owner's claim.
std::shared_ptr<VulkanFutureDeviceAllocationState>
VulkanRuntime::track_device_local_buffer_allocation(
    std::uint64_t bytes, std::uint32_t memory_type,
    VulkanFutureDeviceAllocationReservation *future, SourceLocation origin) {
  std::lock_guard lock(physical_budget_->mutex);
  if (memory_type >= VK_MAX_MEMORY_TYPES)
    throw std::invalid_argument("Vulkan allocation memory type is invalid");
  const auto heap = memory_type_heap_indices_[memory_type];
  if (heap >= VK_MAX_MEMORY_HEAPS || !memory_heap_capacities_[heap])
    throw std::invalid_argument("Vulkan allocation memory heap is invalid");
  const auto current = device_local_live_buffer_allocation_bytes_.load(
      std::memory_order_relaxed);
  const auto reserved =
      device_local_future_reserved_bytes_.load(std::memory_order_relaxed);
  const auto next = checked::try_add(current, bytes);
  const auto heap_next =
      checked::try_add(device_local_live_by_heap_[heap], bytes);
  const auto physical_heap_next =
      checked::try_add(physical_budget_->live_by_heap[heap], bytes);
  if (!next || !heap_next || !physical_heap_next)
    throw std::overflow_error("Vulkan live device-local allocation overflows");
  const auto physical_reserved = physical_budget_->future_by_heap[heap];
  std::shared_ptr<VulkanFutureDeviceAllocationState> state;
  if (future) {
    if (!future->belongs_to(this) || !future->state_ ||
        !future->state_->active || future->state_->heap_index != heap ||
        future->state_->remaining_bytes < bytes)
      throw std::length_error("Vulkan reserved allocation credit is invalid");
    state = future->state_;
    if (reserved < bytes || physical_reserved < bytes ||
        !vulkan_device_local_future_fits(
            physical_budget_->live_by_heap[heap], physical_reserved, 0,
            physical_budget_->heap_capacities[heap]))
      process_fatal_invariant("Vulkan reserved allocation ledger underflow");
    state->remaining_bytes -= bytes;
    physical_budget_->future_by_heap[heap] = physical_reserved - bytes;
    device_local_future_reserved_bytes_.store(reserved - bytes,
                                              std::memory_order_release);
  } else if (!vulkan_device_local_future_fits(
                 physical_budget_->live_by_heap[heap], physical_reserved, bytes,
                 physical_budget_->allocation_capacity(heap))) {
    throw VulkanAllocationCapacityExceeded(heap, bytes, origin);
  }
  device_local_live_by_heap_[heap] = heap_next.value();
  physical_budget_->live_by_heap[heap] = physical_heap_next.value();
  physical_budget_->publish_charge_locked(heap);
  device_local_live_buffer_allocation_bytes_.store(next.value(),
                                                   std::memory_order_release);
  // The physical-budget lock serializes this runtime's allocation updates.
  device_local_peak_buffer_allocation_bytes_.store(
      std::max(next.value(), device_local_peak_buffer_allocation_bytes_.load(
                                 std::memory_order_relaxed)),
      std::memory_order_release);
  return state;
}

// The charge is retired once, after the final shared allocation reference.
void VulkanRuntime::release_device_local_buffer_allocation(
    std::uint64_t bytes, std::uint32_t heap_index,
    const std::shared_ptr<VulkanFutureDeviceAllocationState> &state) noexcept {
  std::lock_guard lock(physical_budget_->mutex);
  const auto current = device_local_live_buffer_allocation_bytes_.load(
      std::memory_order_relaxed);
  if (heap_index >= VK_MAX_MEMORY_HEAPS || current < bytes ||
      device_local_live_by_heap_[heap_index] < bytes ||
      physical_budget_->live_by_heap[heap_index] < bytes)
    process_fatal_invariant("Vulkan live device-local allocation underflow");
  if (state && state->active) {
    const auto remaining = checked::try_add(state->remaining_bytes, bytes);
    const auto reserved = checked::try_add(
        device_local_future_reserved_bytes_.load(std::memory_order_relaxed),
        bytes);
    const auto physical_reserved =
        checked::try_add(physical_budget_->future_by_heap[heap_index], bytes);
    if (state->heap_index != heap_index || !remaining ||
        remaining.value() > state->original_bytes || !reserved ||
        !physical_reserved)
      process_fatal_invariant("Vulkan reserved allocation credit overflow");
    state->remaining_bytes = remaining.value();
    physical_budget_->future_by_heap[heap_index] = physical_reserved.value();
    device_local_future_reserved_bytes_.store(reserved.value(),
                                              std::memory_order_release);
  }
  device_local_live_by_heap_[heap_index] -= bytes;
  physical_budget_->live_by_heap[heap_index] -= bytes;
  physical_budget_->publish_charge_locked(heap_index);
  physical_budget_->notify_progress_locked();
  device_local_live_buffer_allocation_bytes_.store(current - bytes,
                                                   std::memory_order_release);
}

// Construction capture observes every physical heap, while the shared live
// ledger continues to charge only device-local memory. The final shared
// buffer reference releases whichever authorities were acquired here.
void VulkanDeviceBuffer::track_device_local_allocation(
    std::uint32_t memory_type,
    VulkanFutureDeviceAllocationReservation *future, SourceLocation origin) {
  const auto charge =
      checked::try_narrow<std::uint64_t>(impl_->allocation_size);
  if (!charge)
    throw std::overflow_error("Vulkan buffer allocation exceeds uint64");
  impl_->device_local_charge.bytes = charge.value();
  impl_->device_local_charge.heap_index =
      impl_->runtime->memory_type_heap_indices_[memory_type];
  const bool device_local =
      bool(impl_->properties & vk::MemoryPropertyFlagBits::eDeviceLocal);
  if (device_local) {
    impl_->device_local_charge.future_state =
        impl_->runtime->track_device_local_buffer_allocation(charge.value(),
                                                             memory_type, future, origin);
    impl_->device_local_charge.runtime = impl_->runtime.get();
  } else if (future) {
    throw std::invalid_argument("reserved allocation is not device local");
  }
  if (active_request_capacity_capture &&
      active_request_capacity_capture->runtime == impl_->runtime.get()) {
    retain_captured_allocation(active_request_capacity_capture, charge.value(),
                               impl_->device_local_charge.heap_index,
                               device_local);
    impl_->device_local_charge.capture_state = active_request_capacity_capture;
  }
}

VulkanDeviceBuffer::VulkanDeviceBuffer(
    std::shared_ptr<VulkanRuntime> runtime, vk::DeviceSize size,
    vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties,
    bool force_staging, VulkanBufferMappingMode mapping_mode,
    VulkanFutureDeviceAllocationReservation *future,
    vulformer::SourceLocation origin) {

  if (!runtime) {
    throw std::runtime_error("VulkanDeviceBuffer: null runtime");
  }
  usage = addressable_buffer_usage(usage);
  const auto physical_size = physical_buffer_size(size, usage);
  runtime->validate_buffer_create_size(physical_size);

  impl_ = std::make_shared<Impl>(std::move(runtime), size);
  impl_->usage = usage;
  impl_->storage_identity =
      next_vulkan_buffer_identity.fetch_add(1, std::memory_order_relaxed);
  impl_->force_staging = force_staging;

  vk::BufferCreateInfo buffer_info({}, physical_size, usage);
  impl_->buffer = startup_vulkan_call("vkCreateBuffer",
      impl_->runtime->place().device_id, impl_->runtime->runtime_identity(), physical_size,
      [&] { return impl_->runtime->device().createBufferUnique(buffer_info); });

  vk::MemoryRequirements mem_reqs =
      impl_->runtime->device().getBufferMemoryRequirements(*impl_->buffer);
  impl_->allocation_size = mem_reqs.size;
  uint32_t memory_type =
      impl_->runtime->find_memory_type(mem_reqs.memoryTypeBits, properties);
  impl_->properties = impl_->runtime->memory_type_properties(memory_type);

  // Publish the exact live charge before allocation so future admission
  // cannot spend these bytes while the driver creates/binds the buffer.
  // Impl releases the charge if any later constructor step throws.
  track_device_local_allocation(memory_type, future, origin);
  impl_->memory =
      impl_->runtime->allocate_buffer_memory(mem_reqs.size, memory_type, usage);

  startup_vulkan_call("vkBindBufferMemory", impl_->runtime->place().device_id,
      impl_->runtime->runtime_identity(), physical_size, [&] {
        impl_->runtime->device().bindBufferMemory(*impl_->buffer, *impl_->memory, 0);
      });
  if (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
    impl_->device_address =
        impl_->runtime->query_buffer_device_address(*impl_->buffer);
  }
  if (mapping_mode == VulkanBufferMappingMode::Persistent) {
    if (!(impl_->properties & vk::MemoryPropertyFlagBits::eHostVisible))
      throw std::runtime_error(
          "persistent Vulkan mapping requires host-visible memory");
    impl_->persistent_mapping =
        map_host_memory(0, impl_->allocation_size, origin);
  }
  impl_->runtime->observe_allocation(impl_->allocation_observation,
                                     impl_->allocation_size, memory_type,
                                     origin);
  impl_->runtime->instrumentation().vulkan_buffer_allocation_count.fetch_add(
      1, std::memory_order_relaxed);
  if (usage & vk::BufferUsageFlagBits::eStorageBuffer)
    impl_->storage_descriptor_windows =
        impl_->runtime->register_storage_buffer(impl_);
}

VulkanDeviceBuffer::VulkanDeviceBuffer(std::shared_ptr<VulkanRuntime> runtime,
                                       vk::DeviceSize size,
                                       vk::BufferUsageFlags usage,
                                       std::uint32_t memory_type,
                                       VulkanBufferMappingMode mapping_mode,
                                       vulformer::SourceLocation origin) {
  if (!runtime)
    throw std::runtime_error("VulkanDeviceBuffer: null runtime");
  usage = addressable_buffer_usage(usage);
  const auto physical_size = physical_buffer_size(size, usage);
  runtime->validate_buffer_create_size(physical_size);

  impl_ = std::make_shared<Impl>(std::move(runtime), size);
  impl_->usage = usage;
  impl_->storage_identity =
      next_vulkan_buffer_identity.fetch_add(1, std::memory_order_relaxed);
  const vk::BufferCreateInfo buffer_info({}, physical_size, usage);
  impl_->buffer = startup_vulkan_call("vkCreateBuffer",
      impl_->runtime->place().device_id, impl_->runtime->runtime_identity(), physical_size,
      [&] { return impl_->runtime->device().createBufferUnique(buffer_info); });
  const auto requirements =
      impl_->runtime->device().getBufferMemoryRequirements(*impl_->buffer);
  if (memory_type >= 32 ||
      !(requirements.memoryTypeBits & (std::uint32_t{1} << memory_type)))
    throw std::runtime_error(
        "VulkanDeviceBuffer: incompatible explicit memory type");
  impl_->allocation_size = requirements.size;
  impl_->properties = impl_->runtime->memory_type_properties(memory_type);
  // Explicit memory-type construction obeys the same pre-allocation charge.
  track_device_local_allocation(memory_type, nullptr, origin);
  impl_->memory = impl_->runtime->allocate_buffer_memory(requirements.size,
                                                         memory_type, usage);
  startup_vulkan_call("vkBindBufferMemory", impl_->runtime->place().device_id,
      impl_->runtime->runtime_identity(), physical_size, [&] {
        impl_->runtime->device().bindBufferMemory(*impl_->buffer, *impl_->memory, 0);
      });
  if (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
    impl_->device_address =
        impl_->runtime->query_buffer_device_address(*impl_->buffer);
  }
  if (mapping_mode == VulkanBufferMappingMode::Persistent) {
    if (!(impl_->properties & vk::MemoryPropertyFlagBits::eHostVisible))
      throw std::runtime_error(
          "persistent Vulkan mapping requires host-visible memory");
    impl_->persistent_mapping =
        map_host_memory(0, impl_->allocation_size, origin);
  }
  impl_->runtime->observe_allocation(impl_->allocation_observation,
                                     impl_->allocation_size, memory_type,
                                     origin);
  if (usage & vk::BufferUsageFlagBits::eStorageBuffer)
    impl_->storage_descriptor_windows =
        impl_->runtime->register_storage_buffer(impl_);
}

VulkanDeviceBuffer::Impl::~Impl() noexcept {
  for (const auto &window : storage_descriptor_windows)
    runtime->release_storage_buffer(window.index, storage_identity);
}

std::vector<VulkanDeviceBuffer::Impl::StorageDescriptorWindow>
VulkanRuntime::register_storage_buffer(
    const std::shared_ptr<VulkanDeviceBuffer::Impl> &buffer) {
  if (!buffer || buffer->runtime.get() != this || !buffer->buffer ||
      !buffer->memory || !buffer->storage_identity ||
      !(buffer->usage & vk::BufferUsageFlagBits::eStorageBuffer))
    throw std::logic_error("Vulkan storage buffer registration is invalid");
  const auto size = physical_buffer_size(buffer->size, buffer->usage);
  const auto limit = capability_snapshot_.single_storage_buffer_limit();
  const auto alignment = std::max<std::uint64_t>(
      1, capability_snapshot_.min_storage_buffer_offset_alignment);
  if (!limit || !size)
    throw std::length_error("Vulkan storage descriptor range is empty");
  const auto stride = limit >= size
                          ? size
                          : ((limit / 2) / alignment) * alignment;
  if (!stride)
    throw std::length_error("Vulkan descriptor window is too small");
  std::vector<VulkanDeviceBuffer::Impl::StorageDescriptorWindow> windows;
  for (vk::DeviceSize offset = 0;;) {
    windows.push_back({0, offset, std::min<vk::DeviceSize>(limit, size - offset)});
    if (size - offset <= limit)
      break;
    offset += stride;
  }
  std::lock_guard lock(storage_descriptor_mutex_);
  const auto new_slots = windows.size() > free_storage_descriptor_slots_.size()
                             ? windows.size() - free_storage_descriptor_slots_.size()
                             : 0;
  if (storage_descriptor_slots_.size() + new_slots >
      std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("Vulkan storage descriptor slots overflow");
  // Reserve before changing any slot. Returning slots in Impl destruction must
  // remain allocation-free, including a buffer with several descriptor views.
  free_storage_descriptor_slots_.reserve(storage_descriptor_slots_.size() +
                                         new_slots + windows.size());
  storage_descriptor_slots_.reserve(storage_descriptor_slots_.size() + new_slots);
  for (auto &window : windows) {
    if (!free_storage_descriptor_slots_.empty()) {
      window.index = free_storage_descriptor_slots_.back();
      free_storage_descriptor_slots_.pop_back();
    } else {
      window.index = static_cast<std::uint32_t>(storage_descriptor_slots_.size());
      storage_descriptor_slots_.emplace_back();
    }
    auto &slot = storage_descriptor_slots_[window.index];
    if (slot)
      process_fatal_invariant("Vulkan storage descriptor slot is occupied");
    slot = buffer->storage_identity;
  }
  return windows;
}

void VulkanRuntime::release_storage_buffer(std::uint32_t index,
                                           std::uint64_t identity) noexcept {
  std::lock_guard lock(storage_descriptor_mutex_);
  if (index >= storage_descriptor_slots_.size() || !identity ||
      storage_descriptor_slots_[index] != identity)
    process_fatal_invariant("Vulkan storage descriptor slot release");
  storage_descriptor_slots_[index] = 0;
  free_storage_descriptor_slots_.push_back(index);
}

VulkanDescriptorSetLease VulkanRuntime::initialize_fixed_storage_descriptors(
    vk::DescriptorSetLayout layout,
    std::span<const VulkanDeviceBuffer> buffers) {
  if (!layout || buffers.empty())
    throw std::invalid_argument("Vulkan fixed descriptor setup is empty");
  std::vector<VulkanDeviceBuffer> owners;
  std::vector<vk::DescriptorBufferInfo> infos;
  {
    std::lock_guard lock(storage_descriptor_mutex_);
    std::size_t slots = 0;
    for (const auto &buffer : buffers) {
      if (!buffer.impl_ || buffer.transfer_only_view_ ||
          buffer.impl_->storage_descriptor_windows.empty() ||
          buffer.impl_->runtime.get() != this)
        throw std::invalid_argument(
            "Vulkan fixed descriptors contain a foreign buffer");
      for (const auto &window : buffer.impl_->storage_descriptor_windows) {
        if (window.index >= storage_descriptor_slots_.size() ||
            storage_descriptor_slots_[window.index] !=
                buffer.impl_->storage_identity)
          process_fatal_invariant("Vulkan fixed descriptor buffer identity");
        slots = std::max(slots, static_cast<std::size_t>(window.index) + 1);
      }
    }
    if (!capability_snapshot_.storage_buffer_descriptor_count_fits(slots))
      throw std::length_error(
          "Vulkan fixed descriptor table exceeds selected device limit");
    owners.resize(slots);
    infos.resize(slots);
    for (const auto &buffer : buffers) {
      for (const auto &window : buffer.impl_->storage_descriptor_windows) {
        auto &selected = owners[window.index];
        if (selected.is_valid() &&
            selected.storage_identity() != buffer.storage_identity())
          process_fatal_invariant("Vulkan fixed descriptor index aliases owners");
        selected = buffer;
        infos[window.index] =
            vk::DescriptorBufferInfo(buffer.buffer(), window.offset, window.range);
      }
    }
    // A vacant index is never published by one of these owners. Bind it to
    // an already owned buffer so the fixed array has no unbound descriptors.
    for (std::size_t index = 0; index < owners.size(); ++index)
      if (!owners[index].is_valid()) {
        auto &owner = owners[index];
        owner = buffers.front();
        const auto &window = owner.impl_->storage_descriptor_windows.front();
        infos[index] = vk::DescriptorBufferInfo(owner.buffer(), window.offset,
                                                window.range);
      }
  }
  std::vector<std::uint64_t> identities;
  identities.reserve(owners.size());
  for (const auto &owner : owners)
    identities.push_back(owner.storage_identity());
  const std::array counts{static_cast<std::uint32_t>(owners.size())};
  auto lease = acquire_descriptor_set(layout, counts);
  lease.prepare_storage_buffers(infos, identities);
  lease.write_prepared_storage_buffers();
  lease.seal_prepared_storage_buffers(owners);
  return lease;
}

std::tuple<vk::UniqueDescriptorSetLayout, VulkanDescriptorSetLease,
           std::uint32_t>
VulkanRuntime::initialize_fixed_storage_descriptors(
    std::span<const VulkanDeviceBuffer> buffers) {
  if (buffers.empty())
    throw std::invalid_argument("Vulkan fixed descriptor setup is empty");
  std::uint32_t count = 0;
  for (const auto &buffer : buffers) {
    if (!buffer.is_valid() || buffer.runtime().get() != this ||
        !(buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer))
      throw std::invalid_argument(
          "Vulkan fixed descriptors contain a foreign buffer");
    for (const auto &window : buffer.impl_->storage_descriptor_windows) {
      if (window.index == std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("Vulkan fixed descriptor count overflows");
      count = std::max(count, window.index + 1);
    }
  }
  if (!capability_snapshot_.storage_buffer_descriptor_count_fits(count))
    throw std::length_error(
        "Vulkan fixed descriptor table exceeds selected device limit");
  const vk::DescriptorSetLayoutBinding binding(
      0, vk::DescriptorType::eStorageBuffer, count,
      vk::ShaderStageFlagBits::eCompute);
  const vk::DescriptorSetLayoutCreateInfo info({}, 1, &binding);
  auto layout = device().createDescriptorSetLayoutUnique(info);
  auto lease = initialize_fixed_storage_descriptors(*layout, buffers);
  return {std::move(layout), std::move(lease), count};
}

VulkanDeviceBuffer VulkanDeviceBuffer::transfer_only_view() const {
  auto view = *this;
  view.transfer_only_view_ = true;
  if (!view.usage())
    throw std::invalid_argument("Vulkan staging lease lacks transfer usage");
  return view;
}

vk::DeviceAddress VulkanDeviceBuffer::device_address() const {
  if (!impl_ || transfer_only_view_ || !impl_->device_address)
    throw std::runtime_error("Vulkan buffer is not shader-addressable");
  return impl_->device_address;
}

vk::Buffer VulkanDeviceBuffer::buffer() const {
  return impl_ ? *impl_->buffer : vk::Buffer{};
}

vk::DeviceMemory VulkanDeviceBuffer::memory() const {
  return impl_ ? *impl_->memory : vk::DeviceMemory{};
}

const std::shared_ptr<VulkanRuntime> &VulkanDeviceBuffer::runtime() const {
  if (!impl_)
    throw std::runtime_error(diagnostic_reason::runtime_invalid_buffer);
  return impl_->runtime;
}

vk::MemoryPropertyFlags VulkanDeviceBuffer::memory_properties() const {
  return impl_ ? impl_->properties : vk::MemoryPropertyFlags{};
}

std::uint64_t VulkanDeviceBuffer::storage_identity() const {
  return impl_ ? impl_->storage_identity : 0;
}

VulkanBufferInvocationAddress VulkanDeviceBuffer::invocation_address(
    std::uint32_t element_offset) const {
  if (!impl_ || transfer_only_view_ || impl_->storage_descriptor_windows.empty())
    throw std::invalid_argument(
        "Vulkan storage buffer has no descriptor position");
  if (impl_->storage_descriptor_windows.size() != 1)
    throw std::invalid_argument(
        "a multi-window buffer requires a sized slice address");
  return {impl_->storage_descriptor_windows.front().index, element_offset};
}

VulkanBufferInvocationAddress VulkanDeviceBuffer::invocation_address_for_slice(
    std::size_t byte_offset, std::size_t byte_count,
    std::size_t element_bytes) const {
  if (!impl_ || transfer_only_view_ || impl_->storage_descriptor_windows.empty() || !element_bytes ||
      byte_offset % element_bytes || !byte_count ||
      byte_offset > impl_->size || byte_count > impl_->size - byte_offset)
    throw std::invalid_argument("Vulkan storage slice address is invalid");
  for (const auto &window : impl_->storage_descriptor_windows) {
    if (byte_offset < window.offset ||
        byte_offset - window.offset > window.range ||
        byte_count > window.range - (byte_offset - window.offset))
      continue;
    const auto relative = byte_offset - window.offset;
    if (relative % element_bytes ||
        relative / element_bytes > std::numeric_limits<std::uint32_t>::max())
      continue;
    return {window.index, static_cast<std::uint32_t>(relative / element_bytes)};
  }
  throw std::length_error(
      "Vulkan storage slice does not fit one descriptor window");
}

std::mutex &VulkanDeviceBuffer::mapping_mutex() const {
  if (!impl_)
    throw std::runtime_error(diagnostic_reason::mapping_invalid_buffer);
  return impl_->mapping_mutex;
}

bool VulkanDeviceBuffer::persistently_mapped() const noexcept {
  return impl_ && impl_->persistent_mapping;
}

std::byte *VulkanDeviceBuffer::persistent_mapped_data() const noexcept {
  return impl_ ? impl_->persistent_mapping : nullptr;
}

vk::DeviceSize VulkanDeviceBuffer::allocation_size() const noexcept {
  return impl_ ? impl_->allocation_size : 0;
}

std::uint32_t VulkanDeviceBuffer::allocation_heap_index() const noexcept {
  return impl_ ? impl_->device_local_charge.heap_index : VK_MAX_MEMORY_HEAPS;
}

std::byte *
VulkanDeviceBuffer::map_host_memory(vk::DeviceSize offset, vk::DeviceSize bytes,
                                    vulformer::SourceLocation origin) const {
  try {
    return static_cast<std::byte *>(startup_vulkan_call("vkMapMemory",
        impl_->runtime->place().device_id, impl_->runtime->runtime_identity(), bytes,
        [&] { return impl_->runtime->device().mapMemory(*impl_->memory, offset, bytes); }));
  } catch (const vk::SystemError &error) {
    const auto name = impl_->runtime->physical_device_name();
    // Failure-only context without building a separate diagnostic string,
    // before an admitted caller's fatal handler replaces this location.
    vulformer::emit_diagnostic_printf(
            "VULKAN_HOST_MAP_FAILED device=\"%.*s\" runtime=%llu "
        "buffer=%llu buffer_bytes=%llu allocation_bytes=%llu "
        "offset_bytes=%llu map_bytes=%llu heap=%u properties=0x%x "
        "result=%d source=%s:%u error=\"%s\"\n",
        static_cast<int>(name.size()), name.data(),
        static_cast<unsigned long long>(impl_->runtime->runtime_identity()),
        static_cast<unsigned long long>(impl_->storage_identity),
        static_cast<unsigned long long>(impl_->size),
        static_cast<unsigned long long>(impl_->allocation_size),
        static_cast<unsigned long long>(offset),
        static_cast<unsigned long long>(bytes), allocation_heap_index(),
        static_cast<unsigned>(impl_->properties), error.code().value(),
        origin.file_name(), static_cast<unsigned>(origin.line()), error.what());
    std::fflush(stderr);
    throw;
  }
}

VulkanBufferHostAccess::VulkanBufferHostAccess(const VulkanDeviceBuffer &buffer,
                                               vk::DeviceSize offset,
                                               vk::DeviceSize bytes,
                                               vulformer::SourceLocation origin)
    : buffer_(buffer), lock_(buffer_.mapping_mutex()) {
  // O(1) first-party checks, plus one driver map whose cost is unspecified.
  // The caller's O(copied bytes) access holds this exact allocation lock;
  // there is no GPU completion wait or pool-wide lock here.
  if (!bytes || offset > buffer_.size() || bytes > buffer_.size() - offset)
    throw std::invalid_argument("Vulkan host access range exceeds buffer");
  if (!(buffer_.memory_properties() & vk::MemoryPropertyFlagBits::eHostVisible))
    throw std::invalid_argument(
        "Vulkan host access requires host-visible memory");
  if (auto *persistent = buffer_.persistent_mapped_data()) {
    data_ = persistent + offset;
  } else {
    data_ = buffer_.map_host_memory(offset, bytes, origin);
    owns_mapping_ = true;
  }
}

void VulkanBufferHostAccess::finish() noexcept {
  if (owns_mapping_) {
    buffer_.runtime()->device().unmapMemory(buffer_.memory());
    owns_mapping_ = false;
  }
  data_ = nullptr;
}

VulkanBufferHostAccess::~VulkanBufferHostAccess() noexcept { finish(); }

// Retained submissions mark their command leases under the queue lock.
// Keep the command alive through completion, but release its parent pool
// before taking that lock. Otherwise concurrent logit readback can deadlock.
// One region takes constant host recording work. Queue ownership serializes
// one submit and the idle wait, including earlier work of unbounded duration.
static void copy_staged_buffer(VulkanRuntime &runtime, vk::Buffer source,
                               vk::Buffer destination, vk::BufferCopy region) {
  auto lease = runtime.acquire_command_buffer();
  {
    auto access = lease.acquire_host_access();
    const auto command = access.command_buffer();
    command.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    command.copyBuffer(source, destination, 1, &region);
    command.end();
  }
  const auto command = lease.submission_handle();
  const vk::SubmitInfo submit_info(0, nullptr, nullptr, 1, &command);
  lease.mark_submitted();
  {
    std::lock_guard queue_lock(runtime.queue_mutex());
    runtime.submit_compute_queue(submit_info, nullptr);
    runtime.wait_for_compute_queue_idle();
  }
  lease.mark_settled();
}

void VulkanDeviceBuffer::upload(const void *data, std::size_t size,
                                std::size_t offset) const {
  if (!impl_)
    throw std::runtime_error(diagnostic_reason::upload_invalid_buffer);
  if (!data)
    throw std::runtime_error(diagnostic_reason::upload_null_data);
  if (size == 0)
    throw std::runtime_error(diagnostic_reason::upload_empty);

  // Overflow-safe bounds check
  if (offset > (std::size_t)impl_->size ||
      size > (std::size_t)impl_->size - offset) {
    throw std::runtime_error(diagnostic_reason::upload_out_of_range);
  }

  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::HostToDeviceTransfer);

  bool use_staging =
      impl_->force_staging ||
      !(impl_->properties & vk::MemoryPropertyFlagBits::eHostVisible);

  if (use_staging) {
    // GpuDeviceLocal or non-host-visible path
    auto staging_buffer = impl_->runtime->create_buffer(
        size, vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eHostVisible |
            vk::MemoryPropertyFlagBits::eHostCoherent);

    // Direct map on staging buffer to avoid recursive counter increments
    {
      VulkanBufferHostAccess access(staging_buffer, 0, size);
      std::memcpy(access.data(), data, size);
    }

    copy_staged_buffer(*impl_->runtime, staging_buffer.buffer(), *impl_->buffer,
                       vk::BufferCopy(0, offset, size));
    impl_->runtime->instrumentation().staging_upload_count.fetch_add(1);
  } else {
    // Direct map path
    VulkanBufferHostAccess access(*this, offset, size);
    std::memcpy(access.data(), data, size);
    impl_->runtime->instrumentation().direct_map_upload_count.fetch_add(1);
  }
}

void VulkanDeviceBuffer::download(void *data, std::size_t size,
                                  std::size_t offset) const {
  download_to_host(data, size, offset, nullptr, 0);
}

void VulkanDeviceBuffer::download(void *data, std::size_t size,
                                  std::size_t offset,
                                  const VulkanDeviceBuffer &staging,
                                  std::size_t staging_offset) const {
  download_to_host(data, size, offset, &staging, staging_offset);
}

// Both convenience and preallocated readback share bounds, copy, settlement
// and mapping. Only the convenience arm owns a newly allocated staging buffer.
void VulkanDeviceBuffer::download_to_host(void *data, std::size_t size,
                                          std::size_t offset,
                                          const VulkanDeviceBuffer *staging,
                                          std::size_t staging_offset) const {
  if (!impl_)
    throw std::runtime_error(diagnostic_reason::download_invalid_buffer);
  if (!data)
    throw std::runtime_error(diagnostic_reason::download_null_data);
  if (size == 0)
    throw std::runtime_error(diagnostic_reason::download_empty);

  // Overflow-safe bounds check
  if (offset > (std::size_t)impl_->size ||
      size > (std::size_t)impl_->size - offset) {
    throw std::runtime_error(diagnostic_reason::download_out_of_range);
  }

  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::DeviceToHostTransfer);

  bool use_staging =
      impl_->force_staging ||
      !(impl_->properties & vk::MemoryPropertyFlagBits::eHostVisible);

  if (use_staging) {
    // A caller-supplied range is exclusive through copy and host observation.
    // Validate it before allocating commands or touching either destination.
    if (staging) {
      if (!staging->impl_)
        throw std::invalid_argument(
            "Vulkan download staging buffer is invalid");
      if (staging->impl_ == impl_)
        throw std::invalid_argument(
            "Vulkan download staging aliases its source");
      if (staging->impl_->runtime != impl_->runtime)
        throw std::invalid_argument("Vulkan download staging runtime differs");
      if (!(staging->impl_->usage & vk::BufferUsageFlagBits::eTransferDst))
        throw std::invalid_argument(
            "Vulkan download staging lacks transfer-destination usage");
      if (!(staging->impl_->properties &
            vk::MemoryPropertyFlagBits::eHostVisible) ||
          !(staging->impl_->properties &
            vk::MemoryPropertyFlagBits::eHostCoherent))
        throw std::invalid_argument(
            "Vulkan download staging must be host-visible and coherent");
      if (staging_offset > staging->impl_->size ||
          size > staging->impl_->size - staging_offset)
        throw std::invalid_argument(
            "Vulkan download staging range is too small");
      if (offset % 4 || staging_offset % 4 || size % 4)
        throw std::invalid_argument(
            "Vulkan staged download copy ranges must be four-byte aligned");
    }
    auto staging_buffer =
        staging ? *staging
                : impl_->runtime->create_buffer(
                      size, vk::BufferUsageFlagBits::eTransferDst,
                      vk::MemoryPropertyFlagBits::eHostVisible |
                          vk::MemoryPropertyFlagBits::eHostCoherent);

    copy_staged_buffer(*impl_->runtime, *impl_->buffer, staging_buffer.buffer(),
                       vk::BufferCopy(offset, staging_offset, size));

    // Direct map on staging buffer to avoid recursive counter increments
    {
      VulkanBufferHostAccess access(staging_buffer, staging_offset, size);
      std::memcpy(data, access.data(), size);
    }

    impl_->runtime->instrumentation().staging_download_count.fetch_add(1);
  } else {
    // Direct map path
    VulkanBufferHostAccess access(*this, offset, size);
    std::memcpy(data, access.data(), size);
    impl_->runtime->instrumentation().direct_map_download_count.fetch_add(1);
  }
}

// --- VulkanRuntime ---

// Enumerate loader-visible devices without allocating queues or device memory.
std::vector<VulkanPhysicalDeviceSnapshot> discover_vulkan_physical_devices() {
  if (auto devices = VULFORMER_DEVELOPMENT_RESULT(
          device_inventory, std::optional<std::vector<VulkanPhysicalDeviceSnapshot>>{}))
    return std::move(*devices);
  const auto &authority = acquire_vulkan_instance();
  const auto devices =
      (*authority.instance)
          ->enumeratePhysicalDevices(PhysicalDeviceEnumerationDiagnostics(
              "discovery", authority.api_version));
  std::vector<VulkanPhysicalDeviceSnapshot> snapshots;
  snapshots.reserve(devices.size());
  for (std::size_t device_index = 0; device_index < devices.size();
       ++device_index) {
    const auto device = devices[device_index];
    const auto properties = device.getProperties();
    const auto type = device_class(properties.deviceType);
    std::optional<std::array<std::uint8_t, VK_UUID_SIZE>> uuid;
    if (authority.api_version >= VK_API_VERSION_1_1 &&
        properties.apiVersion >= VK_API_VERSION_1_1) {
      const auto identity = query_vulkan_device_uuid(device);
      if (std::any_of(identity.begin(), identity.end(),
                      [](std::uint8_t byte) { return byte != 0; }))
        uuid = identity;
    }
    snapshots.push_back(
        {device_index, properties.deviceName.data(), type,
         type == VulkanPhysicalDeviceClass::Integrated
             ? integrated_dedicated_memory_bytes(
                   device, authority.properties2_available)
             : std::nullopt,
         largest_device_local_heap_capacity(device.getMemoryProperties()),
         properties.driverVersion, uuid});
  }
  order_vulkan_devices_for_selection(snapshots);
  return snapshots;
}

void order_vulkan_devices_for_selection(
    std::vector<VulkanPhysicalDeviceSnapshot> &devices) {
  const auto rank = [](const auto &device) {
    if (device.device_class == VulkanPhysicalDeviceClass::Discrete)
      return 0;
    if (device.device_class == VulkanPhysicalDeviceClass::Integrated)
      return 2;
    return 1;
  };
  const auto precedes = [&](const auto &left, const auto &right) {
    const auto left_rank = rank(left), right_rank = rank(right);
    if (left_rank != right_rank)
      return left_rank < right_rank;
    if (!left.device_uuid || !right.device_uuid)
      return left.device_uuid.has_value() && !right.device_uuid.has_value();
    return *left.device_uuid < *right.device_uuid;
  };
  // Keep class ordinals independent of the loader's current order and
  // preserve each handle's original physical index for runtime selection.
  // The loader normally exposes only a few devices, so this stable
  // insertion sort does not need temporary heap storage.
  for (std::size_t index = 1; index < devices.size(); ++index) {
    std::size_t position = index;
    while (position > 0 && precedes(devices[index], devices[position - 1]))
      --position;
    if (position != index)
      std::rotate(devices.begin() + position, devices.begin() + index,
                  devices.begin() + index + 1);
  }
}

std::optional<std::size_t> resolve_vulkan_device_selector(
    std::span<const VulkanPhysicalDeviceSnapshot> devices,
    std::string_view selector) noexcept {
  constexpr std::string_view physical_prefix = "vulkan:";
  constexpr std::string_view discrete_prefix = "dvulkan:";
  constexpr std::string_view integrated_prefix = "ivulkan:";
  constexpr std::string_view other_prefix = "ovulkan:";
  if (selector.starts_with(physical_prefix)) {
    const auto index =
        parse_device_index(selector.substr(physical_prefix.size()));
    if (!index)
      return std::nullopt;
    const auto found =
        std::find_if(devices.begin(), devices.end(), [&](const auto &device) {
          return device.physical_device_index == index.value();
        });
    return found == devices.end()
               ? std::nullopt
               : std::optional<std::size_t>(found->physical_device_index);
  }
  const auto selected_class =
      selector.starts_with(discrete_prefix)
          ? VulkanPhysicalDeviceClass::Discrete
      : selector.starts_with(integrated_prefix)
          ? VulkanPhysicalDeviceClass::Integrated
          : VulkanPhysicalDeviceClass::Other;
  const auto prefix_size =
      selector.starts_with(discrete_prefix)
          ? discrete_prefix.size()
      : selector.starts_with(integrated_prefix)
          ? integrated_prefix.size()
      : selector.starts_with(other_prefix) ? other_prefix.size() : 0;
  if (prefix_size == 0)
    return std::nullopt;
  const auto ordinal = parse_device_index(selector.substr(prefix_size));
  if (!ordinal)
    return std::nullopt;
  std::size_t class_index = 0;
  for (const auto &device : devices) {
    const bool matches =
        selected_class == VulkanPhysicalDeviceClass::Other
            ? device.device_class != VulkanPhysicalDeviceClass::Discrete &&
                  device.device_class != VulkanPhysicalDeviceClass::Integrated
            : device.device_class == selected_class;
    if (!matches)
      continue;
    if (class_index == ordinal.value())
      return device.physical_device_index;
    ++class_index;
  }
  return std::nullopt;
}

VulkanRuntime::VulkanRuntime(int device_id, VulkanRuntimeOptions options)
    : startup_cache_(options.startup_cache),
      startup_cache_directory_(std::move(options.startup_cache_directory)),
      place_(Place::local_gpu(device_id)) {
  if (execution_diagnostic_kv_trace_enabled())
    allocation_trace_state_ = std::make_unique<VulkanAllocationTraceState>();
  if (!options.command_pool_lane_count ||
      options.cohort_command_pool_lane_count >= options.command_pool_lane_count)
    throw std::invalid_argument(
        "Vulkan command-pool lane capacities are invalid");
  if (execution_diagnostic_timing_enabled() &&
      options.timing_mode == VulkanTimingMode::Disabled) {
    options.timing_mode = VulkanTimingMode::EnabledIfSupported;
    options.timestamp_query_pairs = 256;
  }
  timing_mode_ = options.timing_mode;
  if (options.timing_aggregate_capacity < vulkan_kernel_inventory().size() ||
      (options.timing_mode == VulkanTimingMode::Disabled &&
       options.timestamp_query_pairs != 0))
    throw std::invalid_argument("invalid Vulkan runtime timing configuration");
  runtime_identity_ =
      next_vulkan_runtime_identity.fetch_add(1, std::memory_order_relaxed);
  if (runtime_identity_ == 0)
    throw std::overflow_error("Vulkan runtime identity overflow");
  execution_startup_diagnostic("vulkan", "runtime-construction", "begin",
                                 device_id, runtime_identity_);
  // Discovery and execution must observe one physical ordinal namespace.
  const auto &instance_authority = acquire_vulkan_instance();
  const auto properties2_available = instance_authority.properties2_available;
  const auto instance_api_version = instance_authority.api_version;
  instance_ = instance_authority.instance;

  std::vector<vk::PhysicalDevice> devices =
      (*instance_)
          ->enumeratePhysicalDevices(PhysicalDeviceEnumerationDiagnostics(
              "runtime-construction", instance_api_version));
  if (devices.empty()) {
    throw std::runtime_error("No Vulkan physical devices found");
  }

  const auto [backing_index, heap_capacity] = VULFORMER_DEVELOPMENT_RESULT(
      device_parameters, (std::pair{device_id, std::optional<std::uint64_t>{}}),
      device_id);
  if (device_id < 0 || backing_index < 0 ||
      static_cast<std::size_t>(backing_index) >= devices.size()) {
    // Preserve the runtime instance's actual inventory. A prior discovery
    // may have observed a different loader result; the count alone cannot
    // identify which device disappeared, and retrying may select another GPU.
    auto reason = "Requested Vulkan device_id " + std::to_string(device_id) +
                  " is out of range (found " + std::to_string(devices.size()) +
                  " devices); visible devices:";
    for (std::size_t index = 0; index < devices.size(); ++index)
      reason += " [" + std::to_string(index) + ": " +
                devices[index].getProperties().deviceName.data() + "]";
    throw std::runtime_error(reason);
  }

  physical_device_ = devices[backing_index];

  auto queue_families = startup_vulkan_call("vkGetPhysicalDeviceQueueFamilyProperties", device_id, runtime_identity_, 0,
      [&] { return physical_device_.getQueueFamilyProperties(); });
  uint32_t compute_family = 0xFFFF;
  for (uint32_t i = 0; i < queue_families.size(); ++i) {
    if (queue_families[i].queueFlags & vk::QueueFlagBits::eCompute) {
      compute_family = i;
      break;
    }
  }

  if (compute_family == 0xFFFF) {
    throw std::runtime_error("No compute queue family found on device " +
                             std::to_string(device_id));
  }
  compute_queue_family_index_ = compute_family;

  const auto properties = startup_vulkan_call("vkGetPhysicalDeviceProperties", device_id, runtime_identity_, 0,
      [&] { return physical_device_.getProperties(); });
  const auto memory = startup_vulkan_call("vkGetPhysicalDeviceMemoryProperties", device_id, runtime_identity_, 0,
      [&] { return physical_device_.getMemoryProperties(); });
  const auto device_extensions =
      startup_vulkan_call("vkEnumerateDeviceExtensionProperties", device_id, runtime_identity_, 0,
      [&] { return physical_device_.enumerateDeviceExtensionProperties(); });
  const auto has_device_extension = [&](const char *name) {
    return std::any_of(device_extensions.begin(), device_extensions.end(),
                       [&](const auto &extension) {
                         return std::strcmp(extension.extensionName.data(),
                                            name) == 0;
                       });
  };
  capability_snapshot_.api_version = properties.apiVersion;
  capability_snapshot_.driver_version = properties.driverVersion;
  capability_snapshot_.compute_queue = true;
  capability_snapshot_.storage_buffers =
      properties.limits.maxPerStageDescriptorStorageBuffers != 0 &&
      properties.limits.maxDescriptorSetStorageBuffers != 0;
  capability_snapshot_.max_storage_buffer_range =
      properties.limits.maxStorageBufferRange;
  capability_snapshot_.max_per_stage_storage_buffers =
      properties.limits.maxPerStageDescriptorStorageBuffers;
  capability_snapshot_.max_descriptor_set_storage_buffers =
      properties.limits.maxDescriptorSetStorageBuffers;
  capability_snapshot_.max_workgroup_invocations =
      properties.limits.maxComputeWorkGroupInvocations;
  capability_snapshot_.max_workgroup_size_x =
      properties.limits.maxComputeWorkGroupSize[0];
  capability_snapshot_.max_workgroup_size_y =
      properties.limits.maxComputeWorkGroupSize[1];
  capability_snapshot_.max_workgroup_size_z =
      properties.limits.maxComputeWorkGroupSize[2];
  capability_snapshot_.max_workgroup_count_x =
      properties.limits.maxComputeWorkGroupCount[0];
  capability_snapshot_.max_workgroup_count_y =
      properties.limits.maxComputeWorkGroupCount[1];
  capability_snapshot_.max_workgroup_count_z =
      properties.limits.maxComputeWorkGroupCount[2];
  capability_snapshot_.max_compute_shared_memory_size =
      properties.limits.maxComputeSharedMemorySize;
  capability_snapshot_.min_storage_buffer_offset_alignment =
      properties.limits.minStorageBufferOffsetAlignment;
  capability_snapshot_.non_coherent_atom_size =
      properties.limits.nonCoherentAtomSize;
  capability_snapshot_.max_push_constants_size =
      properties.limits.maxPushConstantsSize;
  capability_snapshot_.max_memory_allocation_count =
      properties.limits.maxMemoryAllocationCount;
  capability_snapshot_.shader_int32 = true;
  capability_snapshot_.shader_float32 = true;

  // Subgroup operations are Vulkan 1.1 properties, not device feature bits.
  // maintenance4 separately bounds a physical VkBuffer; one descriptor's
  // byte range may be smaller than that buffer limit.
  if (properties2_available && properties.apiVersion >= VK_API_VERSION_1_1) {
    const char *properties2_function =
        instance_api_version >= VK_API_VERSION_1_1
            ? "vkGetPhysicalDeviceProperties2"
            : "vkGetPhysicalDeviceProperties2KHR";
    const auto get_properties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2KHR>(
            vkGetInstanceProcAddr(static_cast<VkInstance>(instance()),
                                  properties2_function));
    if (!get_properties2)
      throw std::runtime_error("Vulkan properties2 query is unavailable");
    VkPhysicalDeviceSubgroupProperties subgroup{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    const bool maintenance4_available =
        properties.apiVersion >= VK_API_VERSION_1_3 ||
        has_device_extension(VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
    VkPhysicalDeviceMaintenance4Properties maintenance4{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
    if (maintenance4_available)
      subgroup.pNext = &maintenance4;
    VkPhysicalDeviceProperties2KHR extended_properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR, &subgroup};
    get_properties2(static_cast<VkPhysicalDevice>(physical_device_),
                    &extended_properties);
    if (maintenance4_available)
      capability_snapshot_.max_buffer_size = maintenance4.maxBufferSize;
    const bool compute =
        (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    const bool basic =
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
    capability_snapshot_.subgroup = compute && basic;
    capability_snapshot_.subgroup_arithmetic =
        capability_snapshot_.subgroup &&
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) !=
            0;
    capability_snapshot_.subgroup_clustered =
        capability_snapshot_.subgroup &&
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
    capability_snapshot_.subgroup_shuffle =
        capability_snapshot_.subgroup &&
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    capability_snapshot_.subgroup_shuffle_relative =
        capability_snapshot_.subgroup &&
        (subgroup.supportedOperations &
         VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0;
    capability_snapshot_.subgroup_size =
        capability_snapshot_.subgroup ? subgroup.subgroupSize : 0;
  }

  // Query the storage and arithmetic features separately. Reduced activation
  // storage may use Float32 arithmetic, so native arithmetic is never inferred
  // from the ability to retain a 16-bit scalar in an SSBO.
  const bool buffer_address_core = properties.apiVersion >= VK_API_VERSION_1_2;
  const bool buffer_address_extension =
      has_device_extension(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
  const bool indexing64_extension =
      has_device_extension(VK_EXT_SHADER_64BIT_INDEXING_EXTENSION_NAME);
  VkPhysicalDeviceShader64BitIndexingFeaturesEXT indexing64_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT};
  VkPhysicalDeviceBufferDeviceAddressFeatures buffer_address_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  const bool storage16_core = properties.apiVersion >= VK_API_VERSION_1_1;
  const bool storage16_extension =
      has_device_extension(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
  const bool float16_core = properties.apiVersion >= VK_API_VERSION_1_2;
  const bool float16_extension =
      has_device_extension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  const bool bfloat16_extension =
      has_device_extension(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  const bool integer_dot_core = properties.apiVersion >= VK_API_VERSION_1_3;
  const bool integer_dot_extension =
      has_device_extension(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
  const bool cooperative_matrix_extension =
      has_device_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  const bool cooperative_matrix2_extension =
      has_device_extension(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
  const bool storage8_core = properties.apiVersion >= VK_API_VERSION_1_2;
  const bool storage8_extension =
      has_device_extension(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
  VkPhysicalDevice16BitStorageFeatures storage16_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features float16_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat16_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  VkPhysicalDeviceShaderIntegerDotProductFeatures integer_dot_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV cooperative2_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
  VkPhysicalDeviceVulkanMemoryModelFeatures memory_model_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
  VkPhysicalDevice8BitStorageFeatures storage8_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
  VkPhysicalDeviceFeatures2 queried_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  if (properties2_available) {
    void **tail = &queried_features.pNext;
    if (indexing64_extension) {
      *tail = &indexing64_features;
      tail = &indexing64_features.pNext;
    }
    if (buffer_address_core || buffer_address_extension) {
      *tail = &buffer_address_features;
      tail = &buffer_address_features.pNext;
    }
    if (storage16_core || storage16_extension) {
      *tail = &storage16_features;
      tail = &storage16_features.pNext;
    }
    if (float16_core || float16_extension) {
      *tail = &float16_features;
      tail = &float16_features.pNext;
    }
    if (bfloat16_extension) {
      *tail = &bfloat16_features;
      tail = &bfloat16_features.pNext;
    }
    if (integer_dot_core || integer_dot_extension) {
      *tail = &integer_dot_features;
      tail = &integer_dot_features.pNext;
    }
    if (cooperative_matrix_extension) {
      *tail = &cooperative_features;
      tail = &cooperative_features.pNext;
    }
    if (cooperative_matrix2_extension) {
      *tail = &cooperative2_features;
      tail = &cooperative2_features.pNext;
      if (properties.apiVersion >= VK_API_VERSION_1_3) {
        *tail = &memory_model_features;
        tail = &memory_model_features.pNext;
      }
    }
    if (storage8_core || storage8_extension) {
      *tail = &storage8_features;
      tail = &storage8_features.pNext;
    }
    const char *features2_function = instance_api_version >= VK_API_VERSION_1_1
                                         ? "vkGetPhysicalDeviceFeatures2"
                                         : "vkGetPhysicalDeviceFeatures2KHR";
    const auto get_features2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2KHR>(
            vkGetInstanceProcAddr(static_cast<VkInstance>(instance()),
                                  features2_function));
    if (!get_features2)
      throw std::runtime_error("Vulkan features2 query is unavailable");
    get_features2(static_cast<VkPhysicalDevice>(physical_device_),
                  &queried_features);
    capability_snapshot_.shader_int64 =
        queried_features.features.shaderInt64 == VK_TRUE;
    capability_snapshot_.shader_int16 =
        queried_features.features.shaderInt16 == VK_TRUE;
    capability_snapshot_.storage_buffer_array_dynamic_indexing =
        queried_features.features.shaderStorageBufferArrayDynamicIndexing ==
        VK_TRUE;
    capability_snapshot_.storage_buffer_16bit =
        storage16_features.storageBuffer16BitAccess == VK_TRUE;
    capability_snapshot_.float16 = float16_features.shaderFloat16 == VK_TRUE;
    capability_snapshot_.bfloat16 =
        bfloat16_features.shaderBFloat16Type == VK_TRUE;
    capability_snapshot_.integer_dot =
        integer_dot_features.shaderIntegerDotProduct == VK_TRUE;
    capability_snapshot_.cooperative_matrix =
        cooperative_features.cooperativeMatrix == VK_TRUE;
    capability_snapshot_.cooperative_matrix_nv2 =
        cooperative_matrix2_extension &&
        capability_snapshot_.cooperative_matrix &&
        cooperative2_features.cooperativeMatrixWorkgroupScope == VK_TRUE &&
        cooperative2_features.cooperativeMatrixTensorAddressing == VK_TRUE &&
        cooperative2_features.cooperativeMatrixReductions == VK_TRUE &&
        cooperative2_features.cooperativeMatrixPerElementOperations == VK_TRUE &&
        cooperative2_features.cooperativeMatrixConversions == VK_TRUE &&
        float16_features.shaderFloat16 == VK_TRUE &&
        storage8_features.storageBuffer8BitAccess == VK_TRUE &&
        properties.apiVersion >= VK_API_VERSION_1_3;
    if (cooperative_matrix2_extension &&
        instance_api_version >= VK_API_VERSION_1_3 &&
        capability_snapshot_.cooperative_matrix &&
        memory_model_features.vulkanMemoryModel &&
        cooperative2_features.cooperativeMatrixWorkgroupScope &&
        cooperative2_features.cooperativeMatrixFlexibleDimensions &&
        cooperative2_features.cooperativeMatrixConversions &&
        cooperative2_features.cooperativeMatrixPerElementOperations) {
      const auto query = reinterpret_cast<
          PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
          vkGetInstanceProcAddr(static_cast<VkInstance>(instance()),
              "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
      const auto device = static_cast<VkPhysicalDevice>(physical_device_);
      std::uint32_t count = 0;
      if (query && query(device, &count, nullptr) == VK_SUCCESS && count != 0) {
        std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> shapes(
            count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV});
        if (query(device, &count, shapes.data()) == VK_SUCCESS) {
          const auto supports_tile = [&](std::uint32_t local_size) {
            bool integer_dot = false;
            bool float_accumulator = false;
            for (const auto &shape : std::span(shapes).first(count)) {
              if (shape.scope != VK_SCOPE_WORKGROUP_KHR ||
                  shape.workgroupInvocations != local_size ||
                  shape.MGranularity == 0 || shape.NGranularity == 0 ||
                  kInt16MatrixTileRows % shape.MGranularity != 0 ||
                  kInt16MatrixTileColumns % shape.NGranularity != 0)
                continue;
              float_accumulator |= shape.CType == VK_COMPONENT_TYPE_FLOAT32_KHR ||
                                   shape.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
              integer_dot |= shape.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                             shape.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                             shape.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                             shape.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                             !shape.saturatingAccumulation &&
                             shape.KGranularity != 0 &&
                             kInt16MatrixTileDepth % shape.KGranularity == 0;
            }
            return integer_dot && float_accumulator;
          };
          if (capability_snapshot_.integer_dot && float16_features.shaderInt8) {
            capability_snapshot_.cooperative_matrix_int8_16x64x32 =
                supports_tile(kInt16MatrixTileLocalSize);
            capability_snapshot_.cooperative_matrix_int8_16x64x32_local64 =
                supports_tile(kInt16MatrixTileLocalSize64);
          }
          const auto supports_prefill_product =
              [&](std::uint32_t m, std::uint32_t n, std::uint32_t k,
                  std::uint32_t lanes = kPrefillAttentionMatrixLanes) {
                return std::ranges::any_of(
                    std::span(shapes).first(count), [&](const auto &shape) {
                      return shape.scope == VK_SCOPE_WORKGROUP_KHR &&
                             shape.workgroupInvocations == lanes &&
                             shape.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                             shape.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                             shape.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                             shape.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                             !shape.saturatingAccumulation &&
                             shape.MGranularity && shape.NGranularity &&
                             shape.KGranularity && m % shape.MGranularity == 0 &&
                             n % shape.NGranularity == 0 &&
                             k % shape.KGranularity == 0;
                    });
              };
          capability_snapshot_.cooperative_matrix_prefill_64x32 =
              capability_snapshot_.cooperative_matrix_nv2 &&
              supports_prefill_product(kPrefillAttentionMatrixRows,
                                       kPrefillAttentionMatrixTokens,
                                       kPrefillAttentionMatrixDimensions) &&
              supports_prefill_product(kPrefillAttentionMatrixRows,
                                       kPrefillAttentionMatrixDimensions,
                                       kPrefillAttentionMatrixTokens) &&
              supports_prefill_product(kPrefillAttentionMatrixRows,
                                       kPrefillAttentionMatrixTokens,
                                       kPrefillAttentionMatrixTokens);
          const auto supports_packed_projection =
              [&](PackedPrefillMatrixShape shape) {
                return capability_snapshot_.cooperative_matrix_nv2 &&
                       supports_prefill_product(shape.columns, shape.rows,
                                                shape.depth, shape.rows);
              };
          capability_snapshot_.cooperative_matrix_projection_128x128x32 =
              supports_packed_projection(kQ4KPrefillMatrix128);
          capability_snapshot_.cooperative_matrix_projection_128x64x64 =
              supports_packed_projection(kQ6KPrefillMatrix128);
          capability_snapshot_.cooperative_matrix_projection_256x128x32 =
              supports_packed_projection(kPackedPrefillMatrix256);
        }
      }
    }
  } else {
    const auto features = physical_device_.getFeatures();
    capability_snapshot_.shader_int64 = features.shaderInt64 == VK_TRUE;
    capability_snapshot_.shader_int16 = features.shaderInt16 == VK_TRUE;
    capability_snapshot_.storage_buffer_array_dynamic_indexing =
        features.shaderStorageBufferArrayDynamicIndexing == VK_TRUE;
  }
  if (!buffer_address_features.bufferDeviceAddress)
    throw std::runtime_error(
        "Vulkan device does not support required bufferDeviceAddress feature");
  if (!capability_snapshot_.storage_buffer_array_dynamic_indexing)
    throw std::runtime_error(
        "Vulkan device does not support required "
        "shaderStorageBufferArrayDynamicIndexing feature");
  for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto flags = memory.memoryTypes[i].propertyFlags;
    memory_type_heap_indices_[i] = memory.memoryTypes[i].heapIndex;
    capability_snapshot_.device_local_memory_type |=
        static_cast<bool>(flags & vk::MemoryPropertyFlagBits::eDeviceLocal);
    capability_snapshot_.host_visible_coherent_memory_type |=
        (flags & (vk::MemoryPropertyFlagBits::eHostVisible |
                  vk::MemoryPropertyFlagBits::eHostCoherent)) ==
        (vk::MemoryPropertyFlagBits::eHostVisible |
         vk::MemoryPropertyFlagBits::eHostCoherent);
  }
  for (std::uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
    memory_heap_capacities_[i] = memory.memoryHeaps[i].size;
  }
  capability_snapshot_.device_local_capacity_bytes =
      largest_device_local_heap_capacity(memory);
  capability_snapshot_.timestamp_valid_bits =
      queue_families[compute_family].timestampValidBits;
  capability_snapshot_.timestamp_period = properties.limits.timestampPeriod;
  capability_snapshot_.timestamp_compute_and_graphics =
      properties.limits.timestampComputeAndGraphics == VK_TRUE;
  capability_snapshot_.timestamp_availability =
      classify_vulkan_timestamp_capability(
          capability_snapshot_.timestamp_valid_bits,
          capability_snapshot_.timestamp_period,
          capability_snapshot_.timestamp_compute_and_graphics);
  const bool float_controls_core = properties.apiVersion >= VK_API_VERSION_1_2;
  const bool float_controls_extension =
      has_device_extension(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
  if (properties2_available &&
      (float_controls_core || float_controls_extension)) {
    const char *properties2_function =
        instance_api_version >= VK_API_VERSION_1_1
            ? "vkGetPhysicalDeviceProperties2"
            : "vkGetPhysicalDeviceProperties2KHR";
    const auto get_properties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2KHR>(
            vkGetInstanceProcAddr(static_cast<VkInstance>(instance()),
                                  properties2_function));
    if (get_properties2) {
      VkPhysicalDeviceDriverPropertiesKHR driver_properties{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES_KHR};
      VkPhysicalDeviceFloatControlsPropertiesKHR float_controls{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES_KHR};
      if (float_controls_core)
        float_controls.pNext = &driver_properties;
      VkPhysicalDeviceProperties2KHR extended_properties{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR, &float_controls};
      get_properties2(static_cast<VkPhysicalDevice>(physical_device_),
                      &extended_properties);
      uses_intel_mesa_driver_ =
          driver_properties.driverID == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
      const auto independence = [](VkShaderFloatControlsIndependence value) {
        switch (value) {
        case VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY:
          return VulkanFloatControlsIndependence::ThirtyTwoBitOnly;
        case VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL:
          return VulkanFloatControlsIndependence::All;
        case VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE:
          return VulkanFloatControlsIndependence::None;
        default:
          return VulkanFloatControlsIndependence::Unavailable;
        }
      };
      auto &snapshot = capability_snapshot_.float_controls;
      snapshot.source = float_controls_core
                            ? VulkanFloatControlsSource::Vulkan12Core
                            : VulkanFloatControlsSource::KhrExtension;
      snapshot.denorm_independence =
          independence(float_controls.denormBehaviorIndependence);
      snapshot.rounding_independence =
          independence(float_controls.roundingModeIndependence);
      const auto retain_width = [](std::uint8_t &mask,
                                   VulkanFloatingPointWidth width,
                                   VkBool32 supported) {
        if (supported == VK_TRUE)
          mask |= vulkan_floating_point_width_bit(width);
      };
      retain_width(snapshot.signed_zero_inf_nan_preserve_width_bits,
                   VulkanFloatingPointWidth::Float16,
                   float_controls.shaderSignedZeroInfNanPreserveFloat16);
      retain_width(snapshot.signed_zero_inf_nan_preserve_width_bits,
                   VulkanFloatingPointWidth::Float32,
                   float_controls.shaderSignedZeroInfNanPreserveFloat32);
      retain_width(snapshot.signed_zero_inf_nan_preserve_width_bits,
                   VulkanFloatingPointWidth::Float64,
                   float_controls.shaderSignedZeroInfNanPreserveFloat64);
      retain_width(snapshot.denorm_preserve_width_bits,
                   VulkanFloatingPointWidth::Float16,
                   float_controls.shaderDenormPreserveFloat16);
      retain_width(snapshot.denorm_preserve_width_bits,
                   VulkanFloatingPointWidth::Float32,
                   float_controls.shaderDenormPreserveFloat32);
      retain_width(snapshot.denorm_preserve_width_bits,
                   VulkanFloatingPointWidth::Float64,
                   float_controls.shaderDenormPreserveFloat64);
      retain_width(snapshot.rounding_mode_rte_width_bits,
                   VulkanFloatingPointWidth::Float16,
                   float_controls.shaderRoundingModeRTEFloat16);
      retain_width(snapshot.rounding_mode_rte_width_bits,
                   VulkanFloatingPointWidth::Float32,
                   float_controls.shaderRoundingModeRTEFloat32);
      retain_width(snapshot.rounding_mode_rte_width_bits,
                   VulkanFloatingPointWidth::Float64,
                   float_controls.shaderRoundingModeRTEFloat64);
      const char *forced = std::getenv("VULFORMER_FORCED_CORRECTNESS");
      capability_snapshot_.forced_correctness_lavapipe_float32_denorm =
          forced && std::strcmp(forced, "1") == 0 && float_controls_core &&
          driver_properties.driverID == VK_DRIVER_ID_MESA_LLVMPIPE;
    }
  }
  validate_vulkan_compute_capability(capability_snapshot_);
  if (timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported &&
      options.timestamp_query_pairs == 0)
    throw std::invalid_argument(
        "enabled Vulkan timing requires positive query-pair capacity");
  const auto active_query_pairs =
      timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
              capability_snapshot_.timestamp_availability ==
                  VulkanTimestampAvailability::Supported
          ? options.timestamp_query_pairs
          : 0;
  timing_state_ = std::make_unique<TimingState>(
      active_query_pairs, options.timing_aggregate_capacity);

  // Both full device timing and queue-tail-only timing can correlate GPU
  // completion with host submission. The latter needs no per-kernel queries.
  const char *calibrated_extension = nullptr;
  PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR get_time_domains = nullptr;
  if (execution_diagnostic_queue_timing_enabled() && properties2_available) {
    const char *domain_function = nullptr;
    if (has_device_extension(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) {
      calibrated_extension = VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
      domain_function = "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR";
    } else if (has_device_extension(
                   VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) {
      calibrated_extension = VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
      domain_function = "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT";
    }
    if (domain_function)
      get_time_domains =
          reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
              vkGetInstanceProcAddr(static_cast<VkInstance>(instance()),
                                    domain_function));
    if (get_time_domains) {
      std::uint32_t count = 0;
      if (get_time_domains(static_cast<VkPhysicalDevice>(physical_device_),
                           &count, nullptr) != VK_SUCCESS ||
          count == 0) {
        calibrated_extension = nullptr;
      } else {
        std::vector<VkTimeDomainKHR> domains(count);
        if (get_time_domains(static_cast<VkPhysicalDevice>(physical_device_),
                             &count, domains.data()) != VK_SUCCESS) {
          calibrated_extension = nullptr;
        } else {
          const auto has_domain = [&](VkTimeDomainKHR domain) {
            return std::find(domains.begin(), domains.end(), domain) !=
                   domains.end();
          };
          if (!has_domain(VK_TIME_DOMAIN_DEVICE_KHR) ||
              !has_domain(VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR))
            calibrated_extension = nullptr;
        }
      }
    } else {
      calibrated_extension = nullptr;
    }
  }

  float queue_priority = 1.0f;
  vk::DeviceQueueCreateInfo queue_info({}, compute_queue_family_index_, 1,
                                       &queue_priority);
  std::array<const char *, 12> enabled_device_extensions{};
  std::uint32_t extension_count = 0;
  if (indexing64_features.shader64BitIndexing)
    enabled_device_extensions[extension_count++] =
        VK_EXT_SHADER_64BIT_INDEXING_EXTENSION_NAME;
  if (!buffer_address_core)
    enabled_device_extensions[extension_count++] =
        VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
  if (calibrated_extension)
    enabled_device_extensions[extension_count++] = calibrated_extension;
  if (!float_controls_core && float_controls_extension)
    enabled_device_extensions[extension_count++] =
        VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME;
  if (!storage16_core && storage16_extension)
    enabled_device_extensions[extension_count++] =
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME;
  if (!float16_core && float16_extension)
    enabled_device_extensions[extension_count++] =
        VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
  if (bfloat16_extension)
    enabled_device_extensions[extension_count++] =
        VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME;
  if (!integer_dot_core && integer_dot_extension &&
      capability_snapshot_.integer_dot)
    enabled_device_extensions[extension_count++] =
        VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
  if (capability_snapshot_.cooperative_matrix)
    enabled_device_extensions[extension_count++] =
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
  const bool int8_matrix =
      capability_snapshot_.cooperative_matrix_int8_16x64x32 ||
      capability_snapshot_.cooperative_matrix_int8_16x64x32_local64;
  const bool use_cooperative_matrix2 =
      capability_snapshot_.cooperative_matrix_nv2 || int8_matrix;
  if (use_cooperative_matrix2)
    enabled_device_extensions[extension_count++] =
        VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME;
  if (!storage8_core && storage8_extension &&
      capability_snapshot_.cooperative_matrix_nv2)
    enabled_device_extensions[extension_count++] =
        VK_KHR_8BIT_STORAGE_EXTENSION_NAME;
  vk::PhysicalDeviceFeatures enabled_features;
  enabled_features.shaderInt64 = capability_snapshot_.shader_int64;
  enabled_features.shaderInt16 = capability_snapshot_.shader_int16;
  enabled_features.shaderStorageBufferArrayDynamicIndexing =
      capability_snapshot_.storage_buffer_array_dynamic_indexing;
  vk::PhysicalDevice16BitStorageFeatures enabled_storage16;
  enabled_storage16.storageBuffer16BitAccess =
      capability_snapshot_.storage_buffer_16bit;
  vk::PhysicalDeviceShaderFloat16Int8Features enabled_float16;
  enabled_float16.shaderFloat16 = capability_snapshot_.float16;
  enabled_float16.shaderInt8 = int8_matrix;
  vk::PhysicalDeviceShaderBfloat16FeaturesKHR enabled_bfloat16;
  enabled_bfloat16.shaderBFloat16Type = capability_snapshot_.bfloat16;
  vk::PhysicalDeviceShaderIntegerDotProductFeatures enabled_integer_dot;
  enabled_integer_dot.shaderIntegerDotProduct =
      capability_snapshot_.integer_dot;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR enabled_cooperative{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  enabled_cooperative.cooperativeMatrix =
      capability_snapshot_.cooperative_matrix;
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV enabled_cooperative2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
  if (use_cooperative_matrix2) {
    enabled_cooperative2.cooperativeMatrixWorkgroupScope = VK_TRUE;
    enabled_cooperative2.cooperativeMatrixPerElementOperations = VK_TRUE;
    enabled_cooperative2.cooperativeMatrixConversions = VK_TRUE;
  }
  enabled_cooperative2.cooperativeMatrixTensorAddressing =
      capability_snapshot_.cooperative_matrix_nv2;
  enabled_cooperative2.cooperativeMatrixReductions =
      capability_snapshot_.cooperative_matrix_nv2;
  const bool flexible_matrix = int8_matrix ||
      capability_snapshot_.cooperative_matrix_prefill_64x32 ||
      capability_snapshot_.cooperative_matrix_projection_128x128x32 ||
      capability_snapshot_.cooperative_matrix_projection_128x64x64 ||
      capability_snapshot_.cooperative_matrix_projection_256x128x32;
  enabled_cooperative2.cooperativeMatrixFlexibleDimensions = flexible_matrix;
  VkPhysicalDeviceVulkanMemoryModelFeatures enabled_memory_model{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
  enabled_memory_model.vulkanMemoryModel = flexible_matrix;
  VkPhysicalDevice8BitStorageFeatures enabled_storage8{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
  enabled_storage8.storageBuffer8BitAccess =
      capability_snapshot_.cooperative_matrix_nv2;
  // Only ordinary device addresses are needed; capture/replay and logical
  // multi-device addresses are not part of this runtime's buffer ownership.
  VkPhysicalDeviceBufferDeviceAddressFeatures enabled_buffer_address{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  enabled_buffer_address.bufferDeviceAddress = VK_TRUE;
  VkPhysicalDeviceShader64BitIndexingFeaturesEXT enabled_indexing64{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT};
  void *feature_chain = &enabled_buffer_address;
  void **feature_tail = &enabled_buffer_address.pNext;
  if (indexing64_features.shader64BitIndexing) {
    capability_snapshot_.shader_64bit_indexing = true;
    enabled_indexing64.shader64BitIndexing = VK_TRUE;
    *feature_tail = &enabled_indexing64;
    feature_tail = &enabled_indexing64.pNext;
  }
  VkPhysicalDeviceTimelineSemaphoreFeatures test_timeline{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  if (options.test_only_timeline_semaphore) {
    if (instance_api_version < VK_API_VERSION_1_2 ||
        properties.apiVersion < VK_API_VERSION_1_2)
      throw std::runtime_error("GPU test hold requires Vulkan 1.2 timeline support");
    VkPhysicalDeviceFeatures2 timeline_query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &test_timeline};
    vkGetPhysicalDeviceFeatures2(static_cast<VkPhysicalDevice>(physical_device_),
                                &timeline_query);
    if (!test_timeline.timelineSemaphore)
      throw std::runtime_error("GPU test hold requires timelineSemaphore");
    *feature_tail = &test_timeline;
    feature_tail = &test_timeline.pNext;
  }
#ifdef VK_KHR_copy_memory_indirect
  VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR test_copy{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR};
  if (options.test_only_indirect_copy) {
    if (!has_device_extension(VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME) ||
        instance_api_version < VK_API_VERSION_1_2 || properties.apiVersion < VK_API_VERSION_1_2)
      throw std::runtime_error("indirect copy probe requires VK_KHR_copy_memory_indirect on Vulkan 1.2");
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &test_copy};
    vkGetPhysicalDeviceFeatures2(physical_device_, &features);
    VkPhysicalDeviceCopyMemoryIndirectPropertiesKHR copy_info{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &copy_info};
    vkGetPhysicalDeviceProperties2(physical_device_, &props);
    if (!test_copy.indirectMemoryCopy ||
        !(copy_info.supportedQueues & VkQueueFlags(queue_families[compute_family].queueFlags)))
      throw std::runtime_error("the selected queue cannot run the indirect copy probe");
    test_copy.indirectMemoryToImageCopy = VK_FALSE;
    enabled_device_extensions[extension_count++] = VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME;
    *feature_tail = &test_copy;
    feature_tail = &test_copy.pNext;
  }
#else
  if (options.test_only_indirect_copy)
    throw std::runtime_error("indirect copy probe requires newer Vulkan headers");
#endif
  vk::DeviceCreateInfo device_info({}, 1, &queue_info, 0, nullptr,
                                   extension_count,
                                   enabled_device_extensions.data());
  device_info.pEnabledFeatures = &enabled_features;
  if (storage16_core || storage16_extension) {
    *feature_tail = &enabled_storage16;
    feature_tail = &enabled_storage16.pNext;
  }
  if (float16_core || float16_extension) {
    *feature_tail = &enabled_float16;
    feature_tail = &enabled_float16.pNext;
  }
  if (bfloat16_extension) {
    *feature_tail = &enabled_bfloat16;
    feature_tail = &enabled_bfloat16.pNext;
  }
  if (capability_snapshot_.integer_dot) {
    *feature_tail = &enabled_integer_dot;
    feature_tail = &enabled_integer_dot.pNext;
  }
  if (capability_snapshot_.cooperative_matrix) {
    *feature_tail = &enabled_cooperative;
    feature_tail = &enabled_cooperative.pNext;
  }
  if (use_cooperative_matrix2) {
    *feature_tail = &enabled_cooperative2;
    feature_tail = &enabled_cooperative2.pNext;
  }
  if (flexible_matrix) {
    *feature_tail = &enabled_memory_model;
    feature_tail = &enabled_memory_model.pNext;
  }
  if (capability_snapshot_.cooperative_matrix_nv2) {
    *feature_tail = &enabled_storage8;
    feature_tail = &enabled_storage8.pNext;
  }
  device_info.pNext = feature_chain;
  try {
    device_ = startup_vulkan_call("vkCreateDevice", device_id, runtime_identity_, 0,
        [&] { return physical_device_.createDeviceUnique(device_info); });
  } catch (const vk::SystemError &error) {
    if (diagnostic_record_sink.load(std::memory_order_acquire))
      emit_diagnostic_printf("VULKAN_CREATE_DEVICE_FAILED device=%d result=%d\n",
                             device_id, error.code().value());
    throw std::runtime_error(
        "Vulkan logical device creation failed: stage=create-device index=" +
        std::to_string(device_id) + " name=" + properties.deviceName.data() +
        " vendor=" + std::to_string(properties.vendorID) +
        " device=" + std::to_string(properties.deviceID) +
        " driver=" + std::to_string(properties.driverVersion) +
        " queue_family=" + std::to_string(compute_queue_family_index_) +
        " enabled_extensions=" + std::to_string(extension_count) +
        " cause=" + error.what());
  }

  buffer_device_address_query_ =
      reinterpret_cast<PFN_vkGetBufferDeviceAddress>(vkGetDeviceProcAddr(
          static_cast<VkDevice>(*device_), buffer_address_core
              ? "vkGetBufferDeviceAddress" : "vkGetBufferDeviceAddressKHR"));
  if (!buffer_device_address_query_)
    throw std::runtime_error("Vulkan buffer device address query is unavailable");

  // KVR, request arenas, and attention summaries use this storage/transfer
  // allocation class. Its actual memory type, not the largest advertised
  // local heap, selects the heap on which their future claims are charged.
  const auto selected_probe = startup_vulkan_call("vkCreateBuffer.heap-probe",
      device_id, runtime_identity_, sizeof(float), [&] {
        return device_->createBufferUnique(vk::BufferCreateInfo({}, sizeof(float),
            addressable_buffer_usage(vk::BufferUsageFlagBits::eStorageBuffer |
                vk::BufferUsageFlagBits::eTransferSrc |
                vk::BufferUsageFlagBits::eTransferDst)));
      });
  const auto selected_requirements =
      startup_vulkan_call("vkGetBufferMemoryRequirements.heap-probe", device_id,
          runtime_identity_, sizeof(float),
          [&] { return device_->getBufferMemoryRequirements(*selected_probe); });
  const auto selected_type =
      find_memory_type(selected_requirements.memoryTypeBits,
                       vk::MemoryPropertyFlagBits::eDeviceLocal);
  selected_device_local_heap_index_ = memory_type_heap_indices_[selected_type];
  if (selected_device_local_heap_index_ >= memory.memoryHeapCount ||
      !memory_heap_capacities_[selected_device_local_heap_index_])
    throw std::runtime_error("Vulkan selected device-local heap is invalid");
  capability_snapshot_.device_local_capacity_bytes =
      vulkan_memory_type_heap_capacity(memory, selected_type);
  if (heap_capacity)
    memory_heap_capacities_[selected_device_local_heap_index_] = *heap_capacity;
  physical_budget_ =
      physical_device_budget(device_id, properties, memory_heap_capacities_);
  if (properties2_available &&
      has_device_extension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
    const auto *name = instance_api_version >= VK_API_VERSION_1_1
                           ? "vkGetPhysicalDeviceMemoryProperties2"
                           : "vkGetPhysicalDeviceMemoryProperties2KHR";
    memory_budget_query_ =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
            vkGetInstanceProcAddr(static_cast<VkInstance>(instance()), name));
  }
  {
    std::lock_guard lock(physical_budget_->mutex);
    memory_heap_capacities_ = physical_budget_->heap_capacities;
    refresh_memory_budget_locked();
  }

  compute_queue_ = startup_vulkan_call("vkGetDeviceQueue", device_id, runtime_identity_, 0,
      [&] { return device_->getQueue(compute_queue_family_index_, 0); });
  if (calibrated_extension) {
    const char *timestamp_function =
        std::strcmp(calibrated_extension,
                    VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0
            ? "vkGetCalibratedTimestampsKHR"
            : "vkGetCalibratedTimestampsEXT";
    diagnostic_get_calibrated_timestamps_ =
        reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(vkGetDeviceProcAddr(
            static_cast<VkDevice>(*device_), timestamp_function));
  }

  execution_startup_diagnostic("vulkan", "command-pool-lanes", "begin",
                                 device_id, runtime_identity_);
  command_pool_lanes_.reserve(options.command_pool_lane_count);
  for (std::size_t lane = 0; lane < options.command_pool_lane_count; ++lane)
    command_pool_lanes_.push_back(std::make_shared<VulkanCommandPoolLane>(
        *device_, compute_queue_family_index_));
  execution_startup_diagnostic("vulkan", "command-pool-lanes", "end",
                                 device_id, runtime_identity_);
  cohort_command_pool_lane_count_ = options.cohort_command_pool_lane_count;
  compute_pipeline_cache_state_ = std::make_unique<ComputePipelineCacheState>();
  fence_pool_state_ = std::make_unique<FencePoolState>();
  descriptor_set_pool_state_ = std::make_unique<DescriptorSetPoolState>();
  neutral_zero_state_ = std::make_unique<NeutralZeroState>();
  if (timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported) {
    const auto query_count =
        checked::try_multiply(options.timestamp_query_pairs, std::size_t{2});
    if (!query_count)
      throw std::overflow_error("Vulkan timestamp query capacity overflow");
    const auto narrowed_query_count =
        checked::try_narrow<std::uint32_t>(query_count.value());
    if (!narrowed_query_count)
      throw std::overflow_error("Vulkan timestamp query capacity overflow");
    timing_state_->query_pool =
        device_->createQueryPoolUnique(vk::QueryPoolCreateInfo(
            {}, vk::QueryType::eTimestamp, narrowed_query_count.value()));
  }
  {
    // O(1) amortized registration; no runtime is visible before initialization.
    auto &inventory = *timing_state_->inventory;
    std::lock_guard lock(inventory.mutex);
    inventory.runtimes.push_back(this);
  }
  execution_startup_diagnostic("vulkan", "runtime-construction", "end",
                                 device_id, runtime_identity_);
}

void VulkanRuntime::report_feature_fallback(std::string_view feature,
                                            std::string_view reason,
                                            std::string_view replacement) noexcept {
  if (!execution_diagnostic_warnings_enabled())
    return;
  try {
    std::uint64_t selections;
    {
      // Protect only diagnostic counters. O(F*L) for F distinct fallback
      // reasons and name length L; a first reason copies its metadata. No
      // Vulkan work or log I/O runs under this lock.
      std::lock_guard lock(feature_fallback_mutex_);
      auto found = std::find_if(feature_fallbacks_.begin(), feature_fallbacks_.end(),
          [&](const auto &entry) {
            return entry.feature == feature && entry.reason == reason &&
                   entry.replacement == replacement;
          });
      if (found == feature_fallbacks_.end()) {
        feature_fallbacks_.push_back(
            {std::string(feature), std::string(reason), std::string(replacement), 0});
        found = std::prev(feature_fallbacks_.end());
      }
      if (found->selections == std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("feature fallback counter overflow");
      selections = ++found->selections;
    }
    if ((selections & (selections - 1)) == 0)
      emit_feature_fallback("FEATURE_FALLBACK", runtime_identity_,
                            physical_device_name(), feature, reason,
                            replacement, selections);
  } catch (const std::exception &) {
    // Reporting never changes the selected implementation or strands work.
  }
}

VulkanRuntime::~VulkanRuntime() {
  {
    // O(R) removal before any timing state is destroyed; excludes snapshots.
    auto &inventory = *timing_state_->inventory;
    std::lock_guard lock(inventory.mutex);
    std::erase(inventory.runtimes, this);
  }
  // The last shared owner has gone: no client can update these counters now.
  // Print metadata-only totals before destroying the device/logging context.
  if (execution_diagnostic_warnings_enabled()) {
    try {
      for (const auto &entry : feature_fallbacks_)
        emit_feature_fallback("FEATURE_FALLBACK_TOTAL", runtime_identity_,
                              physical_device_name(), entry.feature, entry.reason,
                              entry.replacement, entry.selections);
    } catch (const std::exception &) {
      // Diagnostic totals do not participate in runtime retirement.
    }
  }

  if (submission_tail_state_) {
    try {
      compute_queue_.waitIdle();
      collect_submission_tails_locked(next_queue_submission_sequence_ - 1);
      for (auto &slot : submission_tail_state_->slots)
        if (slot.mapped_readback)
          device_->unmapMemory(*slot.readback_memory);
      submission_tail_state_.reset();
    } catch (...) {
      process_fatal_invariant("Vulkan runtime invariant");
    }
  }
  if (timing_state_)
    for (const auto &slot : timing_state_->query_slots)
      if (slot.in_use)
        process_fatal_invariant("Vulkan runtime invariant");
  if (timing_state_ && execution_diagnostic_timing_enabled() &&
      execution_diagnostic_detail_logging_enabled()) {
    try {
      auto kernels = timing_snapshot();
      std::sort(kernels.begin(), kernels.end(),
                [](const auto &left, const auto &right) {
                  return left.captured_elapsed_ticks * left.timestamp_period >
                         right.captured_elapsed_ticks * right.timestamp_period;
                });
      const auto measured_rows = std::count_if(
          kernels.begin(), kernels.end(),
          [](const auto &kernel) {
            return kernel.captured_dispatches || kernel.captured_submissions;
          });
      if (measured_rows) {
        emit_diagnostic_printf(
                     "KERNEL_TIMING_TABLE runtime=%llu device=%.*s rows=%zu "
                     "unit=milliseconds scope=diagnostic_capture\n",
                     static_cast<unsigned long long>(runtime_identity_),
                     static_cast<int>(physical_device_name().size()),
                     physical_device_name().data(), measured_rows);
        emit_diagnostic_record(
            "KERNEL_TIMING_COLUMNS kernel_id name dispatches total_ms average_ms "
            "submissions untimed_submissions\n");
      }
      std::uint64_t total_dispatches = 0;
      std::uint64_t total_submissions = 0;
      long double total_ms = 0;
      for (const auto &kernel : kernels) {
        if (!kernel.captured_dispatches && !kernel.captured_submissions)
          continue;
        const auto name = vulkan_kernel_identity(kernel.key.kernel).name();
        const auto kernel_ms = vulkan_timestamp_nanoseconds(
                                   kernel.captured_elapsed_ticks,
                                   kernel.timestamp_period) /
                               1e6;
        const auto untimed = kernel.captured_submissions >
                                     kernel.captured_dispatches
                                 ? kernel.captured_submissions -
                                       kernel.captured_dispatches
                                 : 0;
        total_dispatches += kernel.captured_dispatches;
        total_submissions += kernel.captured_submissions;
        total_ms += kernel_ms;
        emit_diagnostic_printf(
                     "KERNEL_TIMING runtime=%llu kernel_id=%u name=%.*s "
                     "dispatches=%llu total_ms=%.6f average_ms=%.6f "
                     "submissions=%llu untimed_submissions=%llu\n",
                     static_cast<unsigned long long>(runtime_identity_),
                     static_cast<unsigned>(kernel.key.kernel),
                     static_cast<int>(name.size()), name.data(),
                     static_cast<unsigned long long>(kernel.captured_dispatches),
                     kernel_ms,
                     kernel.captured_dispatches
                         ? kernel_ms / kernel.captured_dispatches
                         : 0.0,
                     static_cast<unsigned long long>(kernel.captured_submissions),
                     static_cast<unsigned long long>(untimed));
      }
      if (measured_rows)
        emit_diagnostic_printf(
                     "KERNEL_TIMING_TOTAL runtime=%llu dispatches=%llu "
                     "submissions=%llu sum_ms=%.6Lf\n",
                     static_cast<unsigned long long>(runtime_identity_),
                     static_cast<unsigned long long>(total_dispatches),
                     static_cast<unsigned long long>(total_submissions),
                     total_ms);
    } catch (...) {
      emit_diagnostic_record("KERNEL_TIMING_TABLE unavailable\n");
    }
  }
  if (fence_pool_state_)
    for (const auto &slot : fence_pool_state_->slots)
      if (slot->in_use)
        process_fatal_invariant("Vulkan runtime invariant");
  if (descriptor_set_pool_state_)
    for (const auto &slot : descriptor_set_pool_state_->slots)
      if (slot->in_use)
        process_fatal_invariant("Vulkan runtime invariant");
  if (allocation_trace_state_) {
    neutral_zero_state_.reset();
    const auto &state = *allocation_trace_state_;
    std::lock_guard lock(state.mutex);
    vulformer::emit_diagnostic_printf(
            "VMEM final: runtime=%llu complete=%d allocations=%llu "
                 "releases=%llu live_count=%llu peak_count=%llu bytes=%llu "
                 "live=%llu peak=%llu rows=%zu "
                 "max_memory_allocations=%u\n",
                 static_cast<unsigned long long>(runtime_identity_),
                 state.active && !state.truncated ? 1 : 0,
                 static_cast<unsigned long long>(state.allocations),
                 static_cast<unsigned long long>(state.releases),
                 static_cast<unsigned long long>(state.live_allocations),
                 static_cast<unsigned long long>(state.peak_live_allocations),
                 static_cast<unsigned long long>(state.allocated_bytes),
                 static_cast<unsigned long long>(state.live_bytes),
                 static_cast<unsigned long long>(state.peak_live_bytes),
                 state.rows.size(),
                 capability_snapshot_.max_memory_allocation_count);
    for (const auto &row : state.rows) {
      if (!row.allocations)
        continue;
      vulformer::emit_diagnostic_printf(
            "VMEM final site: %s:%u type=%u heap=%u size_log2=%u "
                   "allocations=%llu releases=%llu bytes=%llu live=%llu "
                   "peak=%llu\n",
                   allocation_trace_source_name(row.file), row.line,
                   row.memory_type, row.heap,
                   row.size_class_log2,
                   static_cast<unsigned long long>(row.allocations),
                   static_cast<unsigned long long>(row.releases),
                   static_cast<unsigned long long>(row.allocated_bytes),
                   static_cast<unsigned long long>(row.live_bytes),
                   static_cast<unsigned long long>(row.peak_live_bytes));
    }
    for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap)
      if (state.peak_by_heap[heap])
        vulformer::emit_diagnostic_printf(
            "VMEM final heap: runtime=%llu heap=%u live=%llu peak=%llu\n",
            static_cast<unsigned long long>(runtime_identity_), heap,
            static_cast<unsigned long long>(state.live_by_heap[heap]),
            static_cast<unsigned long long>(state.peak_by_heap[heap]));
  }
}

VulkanFenceLease
VulkanRuntime::acquire_deferred_fence(vulformer::SourceLocation location) {
  auto runtime = shared_from_this();
  if (!fence_pool_state_)
    throw std::logic_error("Vulkan fence pool is absent");
  std::lock_guard lock(fence_pool_state_->mutex);
  VulkanFenceLease::Slot *slot = fence_pool_state_->free_empty_head;
  if (slot) {
    if (slot->in_use || slot->fence)
      throw std::logic_error("Vulkan fence pool free list is invalid");
    fence_pool_state_->free_empty_head = slot->next_free;
    slot->next_free = nullptr;
  } else {
    auto owned = std::make_unique<VulkanFenceLease::Slot>();
    slot = owned.get();
    fence_pool_state_->slots.push_back(std::move(owned));
  }
  slot->in_use = true;
  slot->acquired_file = location.file_name();
  slot->acquired_line = location.line();
  instrumentation_.prepared_fence_count.fetch_add(1, std::memory_order_relaxed);
  return VulkanFenceLease(std::move(runtime), slot);
}

VulkanFenceLease VulkanRuntime::acquire_fence(vulformer::SourceLocation location) {
  auto lease = acquire_deferred_fence(location);
  materialize_fence_for_submission(lease);
  return lease;
}

void VulkanRuntime::materialize_fence_for_submission(
    const VulkanFenceLease &lease) {
  if (lease.runtime_.get() != this || !lease.slot_ || !fence_pool_state_)
    throw std::logic_error("Vulkan submission fence lease is invalid");
  std::lock_guard lock(fence_pool_state_->mutex);
  if (!lease.slot_->in_use)
    throw std::logic_error("Vulkan submission fence lease is released");
  if (lease.slot_->fence)
    return;
  if (auto *reusable = fence_pool_state_->free_head) {
    if (reusable->in_use || !reusable->fence)
      throw std::logic_error("Vulkan materialized fence free list is invalid");
    fence_pool_state_->free_head = reusable->next_free;
    lease.slot_->fence = std::move(reusable->fence);
    reusable->next_free = fence_pool_state_->free_empty_head;
    fence_pool_state_->free_empty_head = reusable;
    instrumentation_.vulkan_fence_reuse_count.fetch_add(
        1, std::memory_order_relaxed);
    return;
  }
  try {
    lease.slot_->fence = device_->createFenceUnique({});
  } catch (const vk::SystemError &error) {
    // errno is supporting OS context, not a substitute for the Vulkan result.
    const auto errno_after_failure = errno;
    const auto live = std::count_if(
        fence_pool_state_->slots.begin(), fence_pool_state_->slots.end(),
        [](const auto &entry) { return entry->in_use && entry->fence; });
    const auto name = physical_device_name();
    vulformer::emit_diagnostic_printf(
            "Vulkan fence creation failed: device=%.*s result=%d error=%s slots=%zu "
                 "materialized_live=%zu prepared=%llu created=%llu reused=%llu\n",
                 static_cast<int>(name.size()), name.data(), error.code().value(),
                 error.what(), fence_pool_state_->slots.size(), static_cast<std::size_t>(live),
                 static_cast<unsigned long long>(
                     instrumentation_.prepared_fence_count.load(
                         std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     instrumentation_.vulkan_fence_creation_count.load(
                         std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     instrumentation_.vulkan_fence_reuse_count.load(
                         std::memory_order_relaxed)));
#ifdef __linux__
    rlimit descriptors{};
    const bool have_limits = getrlimit(RLIMIT_NOFILE, &descriptors) == 0;
    // Best effort O(D) enumeration of D process descriptors. Under EMFILE the
    // scan may itself fail; report that explicitly instead of claiming zero.
    long long open_descriptors = -1;
    int descriptor_scan_errno = 0;
    if (auto *directory = opendir("/proc/self/fd")) {
      open_descriptors = -1; // Exclude this enumeration's own descriptor.
      errno = 0;
      while (const auto *entry = readdir(directory))
        if (entry->d_name[0] != '.')
          ++open_descriptors;
      descriptor_scan_errno = errno;
      closedir(directory);
      if (descriptor_scan_errno)
        open_descriptors = -1;
    } else {
      descriptor_scan_errno = errno;
    }
    std::fprintf(stderr,
                 "Vulkan fence OS resources: errno_after_failure=%d "
                 "errno_text=%s open_fds=%lld fd_scan_errno=%d "
                 "fd_limits_available=%d fd_soft_limit=%llu fd_hard_limit=%llu\n",
                 errno_after_failure, std::strerror(errno_after_failure),
                 open_descriptors, descriptor_scan_errno, int(have_limits),
                 static_cast<unsigned long long>(descriptors.rlim_cur),
                 static_cast<unsigned long long>(descriptors.rlim_max));
#endif
    // Failure-only O(F^2) metadata census under the fence-pool mutex for F
    // slots. No allocation or GPU wait: distinguish retained handles from
    // completed reusable handles before the admitted driver fault terminates.
    for (std::size_t i = 0; i < fence_pool_state_->slots.size(); ++i) {
      const auto &owner = fence_pool_state_->slots[i];
      if (!owner->in_use || !owner->fence)
        continue;
      bool reported = false;
      for (std::size_t j = 0; j < i; ++j) {
        const auto &prior = fence_pool_state_->slots[j];
        if (prior->in_use && prior->fence &&
            prior->acquired_file == owner->acquired_file &&
            prior->acquired_line == owner->acquired_line) {
          reported = true;
          break;
        }
      }
      if (reported)
        continue;
      const auto count = std::count_if(
          fence_pool_state_->slots.begin(), fence_pool_state_->slots.end(),
          [&](const auto &entry) {
            return entry->in_use && entry->fence &&
                   entry->acquired_file == owner->acquired_file &&
                   entry->acquired_line == owner->acquired_line;
          });
      std::fprintf(stderr, "Vulkan fence owner: %s:%u live=%zu\n",
                   owner->acquired_file, owner->acquired_line,
                   static_cast<std::size_t>(count));
    }
    process_fatal_invariant("Vulkan fence creation failed");
  }
  instrumentation_.vulkan_fence_creation_count.fetch_add(
      1, std::memory_order_relaxed);
}

void VulkanRuntime::reset_fence_for_submission(const VulkanFenceLease &fence) {
  materialize_fence_for_submission(fence);
  device_->resetFences(*fence.slot_->fence);
  instrumentation_.vulkan_fence_submission_reset_count.fetch_add(
      1, std::memory_order_relaxed);
}

VulkanQueueSubmissionIdentity
VulkanRuntime::prepare_queue_submission_locked(vk::Fence fence) {
  if (!fence || next_queue_submission_sequence_ == 0)
    throw std::overflow_error("Vulkan queue submission sequence exhausted");
  if (prepared_queue_submission_sequence_)
    throw std::logic_error("Vulkan queue submission is already prepared");
  const auto sequence = next_queue_submission_sequence_++;
  if (next_queue_submission_sequence_ == 0)
    throw std::overflow_error("Vulkan queue submission sequence exhausted");
  auto result =
      VulkanQueueSubmissionIdentity(runtime_identity_, sequence, fence);
  if (execution_diagnostic_queue_timing_enabled()) {
    // Queue-tail-only capture also needs a sparse host/device calibration to
    // distinguish a true empty queue from a gap between device timestamps.
    if (sequence == 1 ||
        (sequence - 1) % kDiagnosticClockCalibrationSubmissionCadence == 0)
      refresh_diagnostic_clock_calibration_locked(sequence);
    result.clock_calibration_ = diagnostic_clock_calibration_;
  }
  prepared_queue_submission_sequence_ = sequence;
  prepared_queue_fence_ = fence;
  prepared_queue_calibration_ = result.clock_calibration_;
  return result;
}

void VulkanRuntime::submit_compute_queue(const vk::SubmitInfo &info,
                                         vk::Fence fence,
                                         vulformer::SourceLocation source) {
  const bool prepared = prepared_queue_submission_sequence_ != 0;
  if (prepared && (!fence || fence != prepared_queue_fence_))
    process_fatal_invariant("Vulkan prepared submission has no fence");
  if (!prepared && fence)
    process_fatal_invariant("Vulkan fenced submission lacks identity");
  auto sequence = prepared_queue_submission_sequence_;
  auto calibration = prepared_queue_calibration_;
  prepared_queue_submission_sequence_ = 0;
  prepared_queue_fence_ = vk::Fence{};
  prepared_queue_calibration_ = {};
  if (!execution_diagnostic_queue_timing_enabled()) {
    last_queue_submit_sequence_ = sequence;
    last_queue_submit_begin_host_nanoseconds_ = 0;
    startup_vulkan_call("vkQueueSubmit", place_.device_id, runtime_identity_, 0,
                        [&] { compute_queue_.submit(info, fence); });
    return;
  }
  if (!prepared) {
    if (!next_queue_submission_sequence_)
      throw std::overflow_error("Vulkan queue submission sequence exhausted");
    sequence = next_queue_submission_sequence_++;
    if (sequence == 1 ||
        (sequence - 1) % kDiagnosticClockCalibrationSubmissionCadence == 0)
      refresh_diagnostic_clock_calibration_locked(sequence);
    calibration = diagnostic_clock_calibration_;
  }
  SubmissionTailState::Slot *tail = nullptr;
  std::vector<vk::CommandBuffer> commands;
  if (capability_snapshot_.timestamp_availability ==
      VulkanTimestampAvailability::Supported) {
    if (!submission_tail_state_) {
      auto state = std::make_unique<SubmissionTailState>();
      state->pool = device_->createCommandPoolUnique(vk::CommandPoolCreateInfo(
          vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
          compute_queue_family_index_));
      submission_tail_state_ = std::move(state);
    }
    auto &state = *submission_tail_state_;
    for (auto &candidate : state.slots)
      if (!candidate.sequence) {
        tail = &candidate;
        break;
      }
    if (!tail) {
      SubmissionTailState::Slot slot;
      auto allocated =
          device_->allocateCommandBuffersUnique(vk::CommandBufferAllocateInfo(
              *state.pool, vk::CommandBufferLevel::ePrimary, 2));
      slot.head_command = std::move(allocated[0]);
      slot.command = std::move(allocated[1]);
      slot.query = device_->createQueryPoolUnique(
          vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2));
      slot.readback = device_->createBufferUnique(
          vk::BufferCreateInfo({}, 2 * sizeof(std::uint64_t),
                               vk::BufferUsageFlagBits::eTransferDst));
      const auto requirements =
          device_->getBufferMemoryRequirements(*slot.readback);
      const auto memory_type =
          find_memory_type(requirements.memoryTypeBits,
                           vk::MemoryPropertyFlagBits::eHostVisible |
                               vk::MemoryPropertyFlagBits::eHostCoherent);
      slot.readback_memory =
          allocate_buffer_memory(requirements.size, memory_type,
                                 vk::BufferUsageFlagBits::eTransferDst);
      device_->bindBufferMemory(*slot.readback, *slot.readback_memory, 0);
      state.slots.push_back(std::move(slot));
      tail = &state.slots.back();
      tail->mapped_readback = static_cast<const std::uint64_t *>(
          device_->mapMemory(*tail->readback_memory, 0, requirements.size));
    }
    tail->head_command->reset();
    tail->head_command->begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    tail->head_command->resetQueryPool(*tail->query, 0, 2);
    tail->head_command->writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
                                       *tail->query, 0);
    tail->head_command->end();
    tail->command->reset();
    tail->command->begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    tail->command->writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                                  *tail->query, 1);
    tail->command->copyQueryPoolResults(
        *tail->query, 0, 2, *tail->readback, 0, sizeof(std::uint64_t),
        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
    tail->command->end();
    commands.push_back(*tail->head_command);
    if (info.commandBufferCount)
      commands.insert(commands.end(), info.pCommandBuffers,
                      info.pCommandBuffers + info.commandBufferCount);
    commands.push_back(*tail->command);
  }
  auto extended = info;
  if (tail) {
    extended.commandBufferCount = static_cast<std::uint32_t>(commands.size());
    extended.pCommandBuffers = commands.data();
  }
  const auto submit_begin = execution_diagnostic_now_nanoseconds();
  startup_vulkan_call("vkQueueSubmit", place_.device_id, runtime_identity_, 0,
                      [&] { compute_queue_.submit(extended, fence); });
  last_queue_submit_sequence_ = sequence;
  last_queue_submit_begin_host_nanoseconds_ = submit_begin;
  last_queue_submit_source_ = source;
  last_queue_submit_command_buffer_count_ = info.commandBufferCount;
  if (tail) {
    tail->sequence = sequence;
    tail->calibration = calibration;
  }
  if (!prepared)
    record_execution_diagnostic_queue_submission(
        {runtime_identity_, sequence, submit_begin,
         execution_diagnostic_now_nanoseconds(), source.file_name(),
         source.line(), info.commandBufferCount,
         current_execution_diagnostic_pipeline_state()});
}

void VulkanRuntime::collect_submission_tails_locked(
    std::uint64_t covering_sequence) const {
  if (!submission_tail_state_)
    return;
  for (auto &slot : submission_tail_state_->slots) {
    if (!slot.sequence || slot.sequence > covering_sequence)
      continue;
    record_execution_diagnostic_queue_tail(
        {runtime_identity_, slot.sequence, slot.mapped_readback[0],
         slot.mapped_readback[1],
         vulkan_timestamp_mask(capability_snapshot_.timestamp_valid_bits),
         capability_snapshot_.timestamp_period, slot.calibration.device_tick,
         slot.calibration.host_monotonic_nanoseconds,
         slot.calibration.max_deviation_nanoseconds});
    slot.sequence = 0;
  }
}

void VulkanRuntime::wait_for_compute_queue_idle() {
  startup_vulkan_call("vkQueueWaitIdle", place_.device_id, runtime_identity_, 0,
                      [&] { compute_queue_.waitIdle(); });
  collect_submission_tails_locked(next_queue_submission_sequence_ - 1);
}

// Bind the private physical sequence to a retained neutral issuer identity.
CompiledProgramSubmissionIdentity
VulkanRuntime::compiled_program_submission_identity(
    const VulkanQueueSubmissionIdentity &submission) {
  if (!submission || submission.runtime_identity_ != runtime_identity_)
    process_fatal_invariant("Vulkan compiled program submission identity");
  return {shared_from_this(), submission.sequence_};
}

// Queue-prefix proof stays physical; the projected proof names only this call.
CompiledProgramCompletionAuthority VulkanRuntime::compiled_program_completion(
    const VulkanQueueSubmissionIdentity &submission,
    const VulkanQueueCompletionAuthority &completion) {
  if (!completion.covers(submission))
    process_fatal_invariant("Vulkan compiled program completion coverage");
  return completed_invocation(compiled_program_submission_identity(submission));
}

void VulkanRuntime::refresh_diagnostic_clock_calibration_locked(
    std::uint64_t submission_sequence) noexcept {
  if (!diagnostic_get_calibrated_timestamps_) {
    diagnostic_clock_calibration_ = {};
    return;
  }
  const std::array<VkCalibratedTimestampInfoKHR, 2> infos{{
      {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr,
       VK_TIME_DOMAIN_DEVICE_KHR},
      {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr,
       VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR},
  }};
  std::array<std::uint64_t, 2> values{};
  std::uint64_t maximum_deviation = 0;
  if (diagnostic_get_calibrated_timestamps_(
          static_cast<VkDevice>(*device_), infos.size(), infos.data(),
          values.data(), &maximum_deviation) != VK_SUCCESS ||
      values[1] == 0) {
    diagnostic_clock_calibration_ = {};
    return;
  }
  diagnostic_clock_calibration_ = {
      values[0] &
          vulkan_timestamp_mask(capability_snapshot_.timestamp_valid_bits),
      values[1], maximum_deviation, submission_sequence};
}

void VulkanRuntime::finish_queue_submission_locked(
    VulkanQueueSubmissionIdentity &submission) const noexcept {
  if (!submission || submission.runtime_identity_ != runtime_identity_ ||
      submission.submit_end_host_nanoseconds_ != 0 ||
      last_queue_submit_sequence_ != submission.sequence_)
    process_fatal_invariant("Vulkan queue submission diagnostic identity");
  if (execution_diagnostic_queue_timing_enabled()) {
    submission.submit_begin_host_nanoseconds_ =
        last_queue_submit_begin_host_nanoseconds_;
    submission.submit_end_host_nanoseconds_ =
        execution_diagnostic_now_nanoseconds();
  }
  if (submission.submit_end_host_nanoseconds_)
    record_execution_diagnostic_queue_submission(
        {runtime_identity_, submission.sequence_,
         submission.submit_begin_host_nanoseconds_,
         submission.submit_end_host_nanoseconds_,
         last_queue_submit_source_.file_name(),
         last_queue_submit_source_.line(),
         last_queue_submit_command_buffer_count_,
         current_execution_diagnostic_pipeline_state()});
}

VulkanQueueCompletionAuthority VulkanRuntime::wait_for_queue_submission(
    const VulkanQueueSubmissionIdentity &submission,
    ExecutionDiagnosticFenceRole role, std::uint64_t covered_operations,
    std::uint64_t cohort_members) const {
  if (!submission || submission.runtime_identity_ != runtime_identity_ ||
      !submission.fence_)
    throw std::logic_error("Vulkan queue submission identity is invalid");
  if (test_completions_to_hold_.load(std::memory_order_acquire)) {
    std::unique_lock lock(test_completion_mutex_);
    const auto remaining =
        test_completions_to_hold_.load(std::memory_order_relaxed);
    if (remaining) {
      test_completions_to_hold_.store(remaining - 1, std::memory_order_release);
      ++test_completions_blocked_;
      if (!test_first_blocked_completion_sequence_)
        test_first_blocked_completion_sequence_ = submission.sequence_;
      test_completion_condition_.notify_all();
      test_completion_condition_.wait(lock, [&] {
        return test_completion_released_ ||
               test_completion_sequence_to_release_ == submission.sequence_;
      });
      if (!test_completion_released_)
        test_completion_sequence_to_release_ = 0;
      --test_completions_blocked_;
      test_completion_condition_.notify_all();
    }
  }
  if (startup_vulkan_call("submission-fence-wait", place_.device_id,
          runtime_identity_, 0, [&] {
            return wait_for_vulkan_fence(device(), submission.fence_, runtime_identity_,
                                         role, covered_operations, cohort_members);
          }) != vk::Result::eSuccess)
    throw std::runtime_error("Vulkan queue submission fence wait failed");
  {
    std::lock_guard lock(queue_mutex_);
    collect_submission_tails_locked(submission.sequence_);
  }
  if (execution_diagnostic_queue_timing_enabled())
    record_execution_diagnostic_queue_completion(
        {runtime_identity_, submission.sequence_,
         execution_diagnostic_now_nanoseconds()});
  return {runtime_identity_, submission.sequence_};
}

void VulkanRuntime::test_only_hold_next_queue_completions(std::size_t count) {
  std::lock_guard lock(test_completion_mutex_);
  if (!count || test_completions_to_hold_.load(std::memory_order_relaxed) ||
      test_completions_blocked_)
    throw std::logic_error("Vulkan completion test gate is already active");
  test_completions_to_hold_.store(count, std::memory_order_release);
  test_first_blocked_completion_sequence_ = 0;
  test_completion_sequence_to_release_ = 0;
  test_completion_released_ = false;
}

void VulkanRuntime::test_only_release_one_queue_completion() {
  std::unique_lock lock(test_completion_mutex_);
  if (test_completion_released_ || !test_completions_blocked_)
    throw std::logic_error("Vulkan completion test gate is not blocked");
  const auto previously_blocked = test_completions_blocked_;
  if (!test_first_blocked_completion_sequence_ ||
      test_completion_sequence_to_release_)
    throw std::logic_error("Vulkan completion release identity is invalid");
  test_completion_sequence_to_release_ =
      test_first_blocked_completion_sequence_;
  test_completion_condition_.notify_all();
  test_completion_condition_.wait(
      lock, [&] { return test_completions_blocked_ < previously_blocked; });
}

void VulkanRuntime::test_only_release_queue_completions() noexcept {
  std::lock_guard lock(test_completion_mutex_);
  test_completions_to_hold_.store(0, std::memory_order_release);
  test_completion_sequence_to_release_ = 0;
  test_completion_released_ = true;
  test_completion_condition_.notify_all();
}

void VulkanRuntime::test_only_wait_queue_completions_blocked(
    std::size_t count) {
  std::unique_lock lock(test_completion_mutex_);
  test_completion_condition_.wait(
      lock, [&] { return test_completions_blocked_ >= count; });
}

std::uint64_t VulkanRuntime::test_only_queue_submission_count() const {
  std::lock_guard lock(queue_mutex_);
  return next_queue_submission_sequence_ - 1;
}

void VulkanRuntime::release_fence(VulkanFenceLease::Slot *slot) noexcept {
  if (!slot || !fence_pool_state_)
    process_fatal_invariant("Vulkan runtime invariant");
  std::lock_guard lock(fence_pool_state_->mutex);
  if (!slot->in_use || slot->next_free)
    process_fatal_invariant("Vulkan runtime invariant");
  slot->in_use = false;
  auto *&head = slot->fence ? fence_pool_state_->free_head
                            : fence_pool_state_->free_empty_head;
  slot->next_free = head;
  head = slot;
}

VulkanCommandBufferLease
VulkanRuntime::acquire_command_buffer(VulkanCommandBufferKind kind) {
  auto runtime = shared_from_this();
  if (pinned_command_pool_runtime == this) {
    if (!pinned_command_pool_lane)
      throw std::logic_error("Vulkan pinned command-pool lane is absent");
    return pinned_command_pool_lane->acquire(runtime, kind);
  }
  auto lane = select_command_pool_lane();
  if (!lane)
    throw std::logic_error("Vulkan command-pool lane is absent");
  // The selected lane is the immutable recording owner for this acquisition.
  // Keeping settled-buffer reuse local prevents one warm lane from collapsing
  // independently live recordings back onto the same parent-pool mutex.
  return lane->acquire(runtime, kind);
}

VulkanCommandBufferLease VulkanRuntime::acquire_secondary_command_buffer() {
  auto runtime = shared_from_this();
  if (pinned_command_pool_runtime == this) {
    if (!pinned_command_pool_lane)
      throw std::logic_error("Vulkan pinned command-pool lane is absent");
    return pinned_command_pool_lane->acquire(
        runtime, VulkanCommandBufferKind::Secondary);
  }
  auto lane = select_command_pool_lane();
  if (!lane)
    throw std::logic_error("Vulkan command-pool lane is absent");
  return lane->acquire(runtime, VulkanCommandBufferKind::Secondary);
}

VulkanCommandBufferLease
VulkanRuntime::acquire_cohort_secondary_command_buffer(std::size_t lane_index) {
  auto runtime = shared_from_this();
  std::shared_ptr<VulkanCommandPoolLane> lane;
  {
    std::lock_guard lock(command_pool_lanes_mutex_);
    if (lane_index >= cohort_command_pool_lane_count_ ||
        lane_index >= command_pool_lanes_.size())
      throw std::out_of_range(
          "Vulkan cohort secondary command-pool lane is out of range");
    lane = command_pool_lanes_[lane_index];
  }
  return lane->acquire(runtime, VulkanCommandBufferKind::Secondary);
}

void VulkanRuntime::ensure_cohort_command_pool_lane_capacity(
    std::size_t lane_count) {
  if (!lane_count)
    throw std::invalid_argument(
        "Vulkan cohort command-pool lane capacity must be positive");
  const auto required = checked::try_add(lane_count, std::size_t{1});
  if (!required)
    throw std::overflow_error("Vulkan command-pool lane capacity overflows");
  std::lock_guard lock(command_pool_lanes_mutex_);
  while (command_pool_lanes_.size() < required.value())
    command_pool_lanes_.push_back(std::make_shared<VulkanCommandPoolLane>(
        *device_, compute_queue_family_index_));
  cohort_command_pool_lane_count_ =
      std::max(cohort_command_pool_lane_count_, lane_count);
}

VulkanCommandPoolLaneScope
VulkanRuntime::pin_cohort_command_pool_lane(std::size_t lane_index) {
  std::lock_guard lock(command_pool_lanes_mutex_);
  if (lane_index >= command_pool_lanes_.size())
    throw std::out_of_range("Vulkan cohort command-pool lane is out of range");
  return VulkanCommandPoolLaneScope(shared_from_this(),
                                    command_pool_lanes_[lane_index]);
}

// Allocates only a logical topology identity. Physical descriptor slots are
// reserved lazily at the exact graph-node ordinals observed while pinned.
VulkanDescriptorSetSequence VulkanRuntime::create_descriptor_set_sequence(
    bool replaceable_topology) {
  if (!descriptor_set_pool_state_)
    throw std::logic_error("Vulkan descriptor-set pool is absent");
  std::lock_guard lock(descriptor_set_pool_state_->mutex);
  if (descriptor_set_pool_state_->next_sequence_identity ==
      std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("Vulkan descriptor sequence identity overflows");
  const auto identity = descriptor_set_pool_state_->next_sequence_identity++;
  const auto [unused, inserted] =
      descriptor_set_pool_state_->sequences.emplace(
          identity, DescriptorSetPoolState::Sequence{
                        std::nullopt, 1, replaceable_topology});
  if (!inserted)
    throw std::logic_error("Vulkan descriptor sequence identity is duplicated");
  return VulkanDescriptorSetSequence(shared_from_this(), identity);
}

VulkanCommandPoolLaneAccess VulkanRuntime::acquire_command_pool_access() const {
  auto lane = select_command_pool_lane();
  if (!lane)
    throw std::logic_error("Vulkan command-pool lane is absent");
  return VulkanCommandPoolLaneAccess(std::move(lane), nullptr);
}

std::size_t VulkanRuntime::command_pool_lane_count() const {
  std::lock_guard lock(command_pool_lanes_mutex_);
  return command_pool_lanes_.size();
}

std::shared_ptr<VulkanCommandPoolLane>
VulkanRuntime::select_command_pool_lane() const {
  std::lock_guard lock(command_pool_lanes_mutex_);
  if (command_pool_lanes_.empty())
    return {};
  const auto selected =
      next_command_pool_lane_.fetch_add(1, std::memory_order_relaxed);
  const auto generic_lanes =
      command_pool_lanes_.size() - cohort_command_pool_lane_count_;
  return command_pool_lanes_[cohort_command_pool_lane_count_ +
                             selected % generic_lanes];
}

std::shared_ptr<VulkanCommandPoolLane>
VulkanCommandPoolLaneTestPeer::create_lane(
    const std::shared_ptr<VulkanRuntime> &runtime) {
  if (!runtime)
    throw std::invalid_argument("test command-pool lane runtime is absent");
  return std::make_shared<VulkanCommandPoolLane>(
      runtime->device(), runtime->compute_queue_family_index());
}

VulkanCommandBufferLease VulkanCommandPoolLaneTestPeer::acquire(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::shared_ptr<VulkanCommandPoolLane> &lane,
    VulkanCommandBufferKind kind) {
  if (!runtime || !lane)
    throw std::invalid_argument("test command-pool lane is absent");
  return lane->acquire(runtime, kind);
}

const void *VulkanCommandPoolLaneTestPeer::lane_identity(
    const VulkanCommandBufferLease &lease) {
  return lease.lane_.get();
}

VulkanDescriptorSetLease VulkanRuntime::acquire_descriptor_set(
    vk::DescriptorSetLayout layout, std::uint32_t storage_buffer_descriptors,
    vulformer::SourceLocation location) {
  if (!layout || storage_buffer_descriptors == 0)
    throw std::invalid_argument("invalid Vulkan descriptor-set contract");
  if (!capability_snapshot_.storage_buffer_descriptor_count_fits(
          storage_buffer_descriptors))
    throw std::length_error(
        "Vulkan storage descriptor count exceeds selected device limit");
  if (!descriptor_set_pool_state_)
    throw std::logic_error("Vulkan descriptor-set pool is absent");
  auto runtime = shared_from_this();
  const auto layout_identity = reinterpret_cast<std::uintptr_t>(
      static_cast<VkDescriptorSetLayout>(layout));
  const DescriptorSetPoolState::UniformKey key{layout_identity,
                                               storage_buffer_descriptors};
  std::unique_ptr<VulkanDescriptorSetLease::Slot> discarded;
  std::unique_lock lock(descriptor_set_pool_state_->mutex);
  auto head =
      descriptor_set_pool_state_->uniform_free_heads.try_emplace(key, nullptr)
          .first;
  const bool sequenced = pinned_descriptor_sequence_runtime == this;
  if (pinned_descriptor_sequence_runtime && !sequenced)
    throw std::logic_error("Vulkan descriptor sequence runtime mismatch");
  const auto sequence_key = std::pair{
      pinned_descriptor_sequence_identity,
      sequenced ? pinned_descriptor_sequence_ordinal++ : std::size_t{0}};
  const auto claim_free_locked = [&]() -> VulkanDescriptorSetLease::Slot * {
    auto *slot = head->second;
    if (!slot)
      return nullptr;
    if (slot->in_use || !slot->pool || !slot->set ||
        slot->layout_identity != layout_identity ||
        slot->storage_buffer_descriptors != storage_buffer_descriptors ||
        !slot->storage_buffer_descriptor_counts.empty())
      throw std::logic_error("Vulkan descriptor-set free list is invalid");
    head->second = slot->next_free;
    slot->next_free = nullptr;
    instrumentation_.vulkan_descriptor_set_reuse_count.fetch_add(
        1, std::memory_order_relaxed);
    return slot;
  };
  VulkanDescriptorSetLease::Slot *slot = nullptr;
  if (sequenced)
    slot = descriptor_set_pool_state_->claim_sequence(
        sequence_key, layout_identity, storage_buffer_descriptors,
        std::span<const std::uint32_t>{}, instrumentation_);
  if (!slot)
    slot = claim_free_locked();
  if (!slot) {
    lock.unlock();
    auto owned = std::make_unique<VulkanDescriptorSetLease::Slot>();
    owned->layout_identity = layout_identity;
    owned->storage_buffer_descriptors = storage_buffer_descriptors;
    const vk::DescriptorPoolSize pool_size(vk::DescriptorType::eStorageBuffer,
                                           storage_buffer_descriptors);
    owned->pool =
        device_->createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(
            vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 1,
            pool_size));
    try {
      owned->set = std::move(device_->allocateDescriptorSetsUnique(
          vk::DescriptorSetAllocateInfo(*owned->pool, 1, &layout))[0]);
    } catch (const vk::SystemError &) {
      lock.lock();
      const auto live = std::count_if(
          descriptor_set_pool_state_->slots.begin(),
          descriptor_set_pool_state_->slots.end(),
          [](const auto &entry) { return entry->in_use; });
      vulformer::emit_diagnostic_printf(
            "Vulkan descriptor allocation failed: device=%.*s "
                   "shape=uniform descriptors=%u slots=%zu live=%zu "
                   "created=%llu reused=%llu site=%s:%u\n",
                   static_cast<int>(physical_device_name().size()),
                   physical_device_name().data(), storage_buffer_descriptors,
                   descriptor_set_pool_state_->slots.size(),
                   static_cast<std::size_t>(live),
                   static_cast<unsigned long long>(
                       instrumentation_.vulkan_descriptor_set_creation_count
                           .load(std::memory_order_relaxed)),
                   static_cast<unsigned long long>(
                       instrumentation_.vulkan_descriptor_set_reuse_count.load(
                           std::memory_order_relaxed)),
                   location.file_name(),
                   static_cast<unsigned>(location.line()));
      throw;
    }
    owned->infos.resize(storage_buffer_descriptors);
    owned->written_infos.resize(storage_buffer_descriptors);
    owned->identities.resize(storage_buffer_descriptors);
    owned->written_identities.resize(storage_buffer_descriptors);
    owned->writes.reserve(storage_buffer_descriptors);
    for (std::uint32_t index = 0; index < storage_buffer_descriptors; ++index)
      owned->writes.emplace_back(*owned->set, index, 0, 1,
                                 vk::DescriptorType::eStorageBuffer, nullptr,
                                 &owned->infos[index]);
    instrumentation_.vulkan_descriptor_set_creation_count.fetch_add(
        1, std::memory_order_relaxed);
    lock.lock();
    slot = claim_free_locked();
    if (!slot) {
      slot = owned.get();
      descriptor_set_pool_state_->slots.push_back(std::move(owned));
    } else {
      discarded = std::move(owned);
    }
  }
  if (sequenced && slot->sequence_identity == 0)
    descriptor_set_pool_state_->bind_sequence(sequence_key, slot, head->second);
  slot->in_use = true;
  slot->acquired_file = location.file_name();
  slot->acquired_line = location.line();
  slot->bindings_prepared = false;
  slot->bindings_written = false;
  lock.unlock();
  return VulkanDescriptorSetLease(std::move(runtime), slot);
}

VulkanDescriptorSetLease VulkanRuntime::acquire_descriptor_set(
    vk::DescriptorSetLayout layout,
    std::span<const std::uint32_t> storage_buffer_descriptor_counts,
    vulformer::SourceLocation location) {
  const auto descriptor_total =
      std::accumulate(storage_buffer_descriptor_counts.begin(),
                      storage_buffer_descriptor_counts.end(), std::uint64_t{0});
  if (!layout || storage_buffer_descriptor_counts.empty() ||
      std::ranges::any_of(storage_buffer_descriptor_counts,
                          [](std::uint32_t count) { return count == 0; }) ||
      descriptor_total == 0 ||
      descriptor_total > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("invalid Vulkan descriptor-set contract");
  if (!capability_snapshot_.storage_buffer_descriptor_count_fits(
          descriptor_total))
    throw std::length_error(
        "Vulkan storage descriptor count exceeds selected device limit");
  if (!descriptor_set_pool_state_)
    throw std::logic_error("Vulkan descriptor-set pool is absent");
  auto runtime = shared_from_this();
  const auto layout_identity = reinterpret_cast<std::uintptr_t>(
      static_cast<VkDescriptorSetLayout>(layout));
  const DescriptorSetPoolState::ArrayKey key{
      layout_identity,
      {storage_buffer_descriptor_counts.begin(),
       storage_buffer_descriptor_counts.end()}};
  std::unique_ptr<VulkanDescriptorSetLease::Slot> discarded;
  std::unique_lock lock(descriptor_set_pool_state_->mutex);
  auto head =
      descriptor_set_pool_state_->array_free_heads.try_emplace(key, nullptr)
          .first;
  const bool sequenced = pinned_descriptor_sequence_runtime == this;
  if (pinned_descriptor_sequence_runtime && !sequenced)
    throw std::logic_error("Vulkan descriptor sequence runtime mismatch");
  const auto sequence_key = std::pair{
      pinned_descriptor_sequence_identity,
      sequenced ? pinned_descriptor_sequence_ordinal++ : std::size_t{0}};
  // A returned slot is claimed under the pool mutex; no descriptor or pool
  // can be updated while its previous GPU generation is still live.
  const auto claim_free_locked = [&]() -> VulkanDescriptorSetLease::Slot * {
    auto *slot = head->second;
    if (!slot)
      return nullptr;
    if (slot->in_use || !slot->pool || !slot->set ||
        slot->layout_identity != layout_identity ||
        slot->storage_buffer_descriptor_counts != key.second)
      throw std::logic_error("Vulkan descriptor-set free list is invalid");
    head->second = slot->next_free;
    slot->next_free = nullptr;
    instrumentation_.vulkan_descriptor_set_reuse_count.fetch_add(
        1, std::memory_order_relaxed);
    return slot;
  };
  VulkanDescriptorSetLease::Slot *slot = nullptr;
  if (sequenced)
    slot = descriptor_set_pool_state_->claim_sequence(
        sequence_key, layout_identity,
        static_cast<std::uint32_t>(descriptor_total), key.second,
        instrumentation_);
  if (!slot)
    slot = claim_free_locked();
  if (!slot) {
    // A new descriptor pool belongs only to this tentative slot, so Vulkan
    // driver creation need not hold the runtime-wide free-list mutex.
    lock.unlock();
    auto owned = std::make_unique<VulkanDescriptorSetLease::Slot>();
    owned->layout_identity = layout_identity;
    owned->storage_buffer_descriptors =
        static_cast<std::uint32_t>(descriptor_total);
    owned->storage_buffer_descriptor_counts = key.second;
    const vk::DescriptorPoolSize pool_size(
        vk::DescriptorType::eStorageBuffer,
        static_cast<std::uint32_t>(descriptor_total));
    owned->pool =
        device_->createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo(
            vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 1,
            pool_size));
    try {
      owned->set = std::move(device_->allocateDescriptorSetsUnique(
          vk::DescriptorSetAllocateInfo(*owned->pool, 1, &layout))[0]);
    } catch (const vk::SystemError &) {
      lock.lock();
      const auto live = std::count_if(
          descriptor_set_pool_state_->slots.begin(),
          descriptor_set_pool_state_->slots.end(),
          [](const auto &entry) { return entry->in_use; });
      vulformer::emit_diagnostic_printf(
            "Vulkan descriptor allocation failed: device=%.*s "
                   "shape=array descriptors=%llu slots=%zu live=%zu "
                   "created=%llu reused=%llu site=%s:%u\n",
                   static_cast<int>(physical_device_name().size()),
                   physical_device_name().data(),
                   static_cast<unsigned long long>(descriptor_total),
                   descriptor_set_pool_state_->slots.size(),
                   static_cast<std::size_t>(live),
                   static_cast<unsigned long long>(
                       instrumentation_.vulkan_descriptor_set_creation_count
                           .load(std::memory_order_relaxed)),
                   static_cast<unsigned long long>(
                       instrumentation_.vulkan_descriptor_set_reuse_count.load(
                           std::memory_order_relaxed)),
                   location.file_name(),
                   static_cast<unsigned>(location.line()));
      throw;
    }
    owned->infos.resize(descriptor_total);
    owned->written_infos.resize(descriptor_total);
    owned->identities.resize(descriptor_total);
    owned->written_identities.resize(descriptor_total);
    owned->writes.reserve(storage_buffer_descriptor_counts.size());
    std::size_t descriptor_offset = 0;
    for (std::uint32_t index = 0;
         index < storage_buffer_descriptor_counts.size(); ++index) {
      owned->writes.emplace_back(*owned->set, index, 0,
                                 storage_buffer_descriptor_counts[index],
                                 vk::DescriptorType::eStorageBuffer, nullptr,
                                 owned->infos.data() + descriptor_offset);
      descriptor_offset += storage_buffer_descriptor_counts[index];
    }
    instrumentation_.vulkan_descriptor_set_creation_count.fetch_add(
        1, std::memory_order_relaxed);
    lock.lock();
    slot = claim_free_locked();
    if (!slot) {
      slot = owned.get();
      descriptor_set_pool_state_->slots.push_back(std::move(owned));
    } else {
      discarded = std::move(owned);
    }
  }
  if (sequenced && slot->sequence_identity == 0)
    descriptor_set_pool_state_->bind_sequence(sequence_key, slot, head->second);
  slot->in_use = true;
  slot->acquired_file = location.file_name();
  slot->acquired_line = location.line();
  slot->bindings_prepared = false;
  slot->bindings_written = false;
  lock.unlock();
  return VulkanDescriptorSetLease(std::move(runtime), slot);
}

VulkanRuntimeNeutralZeroBinding VulkanRuntime::acquire_neutral_zero_binding() {
  if (!neutral_zero_state_)
    throw std::logic_error("Vulkan neutral-zero storage is absent");
  std::lock_guard lock(neutral_zero_state_->mutex);
  if (!neutral_zero_state_->buffer) {
    constexpr vk::DeviceSize size = sizeof(float);
    const auto usage =
        addressable_buffer_usage(vk::BufferUsageFlagBits::eStorageBuffer);
    auto buffer = device_->createBufferUnique(vk::BufferCreateInfo(
        {}, size, usage));
    const auto requirements = device_->getBufferMemoryRequirements(*buffer);
    const auto memory_type =
        find_memory_type(requirements.memoryTypeBits,
                         vk::MemoryPropertyFlagBits::eHostVisible |
                             vk::MemoryPropertyFlagBits::eHostCoherent);
    const bool device_local =
        static_cast<bool>(memory_type_properties(memory_type) &
                          vk::MemoryPropertyFlagBits::eDeviceLocal);
    VulkanDeviceLocalAllocationCharge pending_charge;
    if (device_local) {
      // Even the runtime-owned scalar must enter the live ledger before the
      // driver allocation; the local guard retires a failed preparation.
      track_device_local_buffer_allocation(requirements.size, memory_type);
      pending_charge.runtime = this;
      pending_charge.bytes = requirements.size;
      pending_charge.heap_index = memory_type_heap_indices_[memory_type];
    }
    auto memory = allocate_buffer_memory(requirements.size, memory_type, usage);
    device_->bindBufferMemory(*buffer, *memory, 0);
    const float zero = 0.0F;
    void *mapped = device_->mapMemory(*memory, 0, size);
    std::memcpy(mapped, &zero, sizeof(zero));
    device_->unmapMemory(*memory);
    const auto storage_identity =
        next_vulkan_buffer_identity.fetch_add(1, std::memory_order_relaxed);
    if (storage_identity == 0)
      throw std::overflow_error("Vulkan storage identity overflow");
    neutral_zero_state_->device_address = query_buffer_device_address(*buffer);
    neutral_zero_state_->buffer = std::move(buffer);
    neutral_zero_state_->memory = std::move(memory);
    neutral_zero_state_->storage_identity = storage_identity;
    observe_allocation(neutral_zero_state_->allocation_observation,
                       requirements.size, memory_type,
                       vulformer::SourceLocation::current());
    if (device_local) {
      neutral_zero_state_->device_local_charge.runtime = this;
      neutral_zero_state_->device_local_charge.bytes = requirements.size;
      neutral_zero_state_->device_local_charge.heap_index =
          memory_type_heap_indices_[memory_type];
      pending_charge.runtime = nullptr;
      pending_charge.bytes = 0;
    }
  }
  return {*neutral_zero_state_->buffer, neutral_zero_state_->storage_identity,
          sizeof(float), neutral_zero_state_->device_address};
}

void VulkanRuntime::release_descriptor_set(
    VulkanDescriptorSetLease::Slot *slot) noexcept {
  if (!slot || !descriptor_set_pool_state_)
    process_fatal_invariant("Vulkan runtime invariant");
  std::lock_guard lock(descriptor_set_pool_state_->mutex);
  if (!slot->in_use || slot->next_free)
    process_fatal_invariant("Vulkan runtime invariant");
  slot->in_use = false;
  if (slot->sequence_identity)
    return;
  VulkanDescriptorSetLease::Slot **head = nullptr;
  if (slot->storage_buffer_descriptor_counts.empty()) {
    const DescriptorSetPoolState::UniformKey key{
        slot->layout_identity, slot->storage_buffer_descriptors};
    const auto found = descriptor_set_pool_state_->uniform_free_heads.find(key);
    if (found == descriptor_set_pool_state_->uniform_free_heads.end())
      process_fatal_invariant("Vulkan runtime invariant");
    head = &found->second;
  } else {
    const DescriptorSetPoolState::ArrayKey key{
        slot->layout_identity, slot->storage_buffer_descriptor_counts};
    const auto found = descriptor_set_pool_state_->array_free_heads.find(key);
    if (found == descriptor_set_pool_state_->array_free_heads.end())
      process_fatal_invariant("Vulkan runtime invariant");
    head = &found->second;
  }
  slot->next_free = *head;
  *head = slot;
}

// Retires one graph topology only after all of its physical commands have
// settled, returning each private set to its original shape-specific pool.
void VulkanRuntime::release_descriptor_set_sequence(
    std::uint64_t identity) noexcept {
  if (!identity || !descriptor_set_pool_state_)
    process_fatal_invariant("Vulkan descriptor sequence release owner");
  std::lock_guard lock(descriptor_set_pool_state_->mutex);
  auto begin =
      descriptor_set_pool_state_->sequence_slots.lower_bound({identity, 0});
  auto end = descriptor_set_pool_state_->sequence_slots.upper_bound(
      {identity, std::numeric_limits<std::size_t>::max()});
  for (auto it = begin; it != end; ++it) {
    auto *slot = it->second;
    if (!slot || slot->in_use || slot->next_free ||
        slot->sequence_identity != identity || !slot->pool || !slot->set) {
      const std::array context{
          ProcessFatalContextValue{"sequence", identity},
          ProcessFatalContextValue{"ordinal", it->first.second},
          ProcessFatalContextValue{"slot_present", slot != nullptr},
          ProcessFatalContextValue{"in_use", slot && slot->in_use},
          ProcessFatalContextValue{"free_linked", slot && slot->next_free},
          ProcessFatalContextValue{"actual_sequence",
                                   slot ? slot->sequence_identity : 0}};
      process_fatal_invariant_with_context(
          "Vulkan descriptor sequence release state", context);
    }
    descriptor_set_pool_state_->release_sequence_slot(slot);
  }
  descriptor_set_pool_state_->sequence_slots.erase(begin, end);
  if (descriptor_set_pool_state_->sequences.erase(identity) != 1)
    process_fatal_invariant("Vulkan descriptor sequence length owner");
}

// The first steady preparation freezes the sequence length; later shorter or
// longer graphs are topology contradictions even if their common prefix fits.
void VulkanRuntime::finish_descriptor_set_sequence(
    std::uint64_t identity, std::size_t ordinal_count) noexcept {
  if (!identity || !descriptor_set_pool_state_)
    process_fatal_invariant("Vulkan descriptor sequence finish owner");
  std::lock_guard lock(descriptor_set_pool_state_->mutex);
  const auto found = descriptor_set_pool_state_->sequences.find(identity);
  if (found == descriptor_set_pool_state_->sequences.end())
    process_fatal_invariant("Vulkan descriptor sequence finish identity");
  auto &sequence = found->second;
  if (!sequence.length) {
    sequence.length = ordinal_count;
    return;
  }
  if (*sequence.length != ordinal_count && !sequence.replaceable) {
    const std::array context{
        ProcessFatalContextValue{"sequence", identity},
        ProcessFatalContextValue{"expected_ordinals", *sequence.length},
        ProcessFatalContextValue{"actual_ordinals", ordinal_count}};
    process_fatal_invariant_with_context("Vulkan descriptor sequence length",
                                         context);
  }
  if (*sequence.length != ordinal_count) {
    if (ordinal_count < *sequence.length) {
      auto begin = descriptor_set_pool_state_->sequence_slots.lower_bound(
          {identity, ordinal_count});
      const auto end = descriptor_set_pool_state_->sequence_slots.upper_bound(
          {identity, std::numeric_limits<std::size_t>::max()});
      for (auto it = begin; it != end; ++it)
        descriptor_set_pool_state_->release_sequence_slot(it->second);
      descriptor_set_pool_state_->sequence_slots.erase(begin, end);
    }
    descriptor_set_pool_state_->advance_sequence(identity);
    sequence.length = ordinal_count;
  }
}

std::uint64_t VulkanRuntime::descriptor_set_sequence_generation(
    std::uint64_t identity) const noexcept {
  if (!identity || !descriptor_set_pool_state_)
    process_fatal_invariant("Vulkan descriptor sequence generation owner");
  std::lock_guard lock(descriptor_set_pool_state_->mutex);
  const auto found = descriptor_set_pool_state_->sequences.find(identity);
  if (found == descriptor_set_pool_state_->sequences.end())
    process_fatal_invariant("Vulkan descriptor sequence generation identity");
  return found->second.generation;
}

// SPV_EXT_shader_64bit_indexing supplies the addressing opt-in without an
// unrelated maintenance5 pipeline-flags prerequisite. Generated modules keep
// their IDs, original instructions and numerical modes. O(W+E*E) host work for
// W words/E entry points, no runtime lock or GPU wait; the temporary copy is
// released after module creation. Unsupported devices use the original words.
vk::UniqueShaderModule VulkanRuntime::create_compute_shader_module(
    std::span<const std::uint32_t> shader_words) const {
  std::vector<std::uint32_t> indexed;
  if (capability_snapshot_.shader_64bit_indexing) {
    constexpr std::size_t kHeaderWords = 5;
    constexpr std::uint32_t kMagic = 0x07230203;
    constexpr std::uint32_t kOpcodeMask = 0xffff;
    constexpr unsigned kWordCountShift = 16;
    constexpr unsigned kBitsPerByte = 8;
    constexpr std::uint32_t kOpExtension = 10, kOpEntryPoint = 15,
                            kOpExecutionMode = 16, kOpCapability = 17,
                            kOpExecutionModeId = 331;
    constexpr std::uint32_t kComputeExecutionModel = 5;
    // Khronos SPV_EXT_shader_64bit_indexing capability/execution-mode values.
    constexpr std::uint32_t kIndexingCapability = 5426, kIndexingMode = 5427;
    constexpr auto extension = [] {
      constexpr char name[] = "SPV_EXT_shader_64bit_indexing";
      std::array<std::uint32_t,
                 (sizeof(name) + sizeof(std::uint32_t) - 1) /
                     sizeof(std::uint32_t)> words{};
      for (std::size_t i = 0; i < sizeof(name); ++i)
        words[i / sizeof(std::uint32_t)] |=
            std::uint32_t(static_cast<unsigned char>(name[i])) <<
            ((i % sizeof(std::uint32_t)) * kBitsPerByte);
      return words;
    }();
    if (shader_words.size() < kHeaderWords || shader_words[0] != kMagic)
      throw std::invalid_argument("invalid Vulkan compute SPIR-V header");
    std::size_t capability_end = kHeaderWords, mode_end = kHeaderWords;
    bool has_capability = false, has_extension = false;
    std::vector<std::uint32_t> entries, enabled_entries;
    // The bounded walk only locates declarations needed by this module
    // transformation; driver/compiler validation still owns general SPIR-V.
    for (std::size_t offset = kHeaderWords; offset < shader_words.size();) {
      const auto count = shader_words[offset] >> kWordCountShift;
      const auto opcode = shader_words[offset] & kOpcodeMask;
      if (!count || count > shader_words.size() - offset)
        throw std::invalid_argument("invalid Vulkan compute SPIR-V instruction");
      if (opcode == kOpCapability) {
        capability_end = offset + count;
        has_capability |= count == 2 &&
                          shader_words[offset + 1] == kIndexingCapability;
      } else if (opcode == kOpExtension) {
        has_extension |= count == extension.size() + 1 &&
            std::equal(extension.begin(), extension.end(),
                       shader_words.begin() + offset + 1);
      } else if (opcode == kOpEntryPoint) {
        mode_end = offset + count;
        if (count >= 4 && shader_words[offset + 1] == kComputeExecutionModel) {
          const auto entry = shader_words[offset + 2];
          if (std::find(entries.begin(), entries.end(), entry) == entries.end())
            entries.push_back(entry);
        }
      } else if (opcode == kOpExecutionMode || opcode == kOpExecutionModeId) {
        mode_end = offset + count;
        if (opcode == kOpExecutionMode && count == 3 &&
            shader_words[offset + 2] == kIndexingMode)
          enabled_entries.push_back(shader_words[offset + 1]);
      }
      offset += count;
    }
    if (entries.empty() || mode_end < capability_end)
      throw std::invalid_argument("Vulkan compute SPIR-V has no compute entry");
    const auto instruction = [](std::uint32_t opcode, std::uint32_t operands) {
      return ((operands + 1) << kWordCountShift) | opcode;
    };
    indexed.reserve(shader_words.size());
    indexed.insert(indexed.end(), shader_words.begin(),
                   shader_words.begin() + capability_end);
    if (!has_capability) {
      indexed.push_back(instruction(kOpCapability, 1));
      indexed.push_back(kIndexingCapability);
    }
    if (!has_extension) {
      indexed.push_back(instruction(kOpExtension, extension.size()));
      indexed.insert(indexed.end(), extension.begin(), extension.end());
    }
    indexed.insert(indexed.end(), shader_words.begin() + capability_end,
                   shader_words.begin() + mode_end);
    for (const auto entry : entries) {
      if (std::find(enabled_entries.begin(), enabled_entries.end(), entry) !=
          enabled_entries.end())
        continue;
      indexed.push_back(instruction(kOpExecutionMode, 2));
      indexed.push_back(entry);
      indexed.push_back(kIndexingMode);
    }
    indexed.insert(indexed.end(), shader_words.begin() + mode_end,
                   shader_words.end());
    shader_words = indexed;
  }
  return startup_vulkan_call("vkCreateShaderModule", place_.device_id,
      runtime_identity_, shader_words.size_bytes(), [&] {
        return device_->createShaderModuleUnique(vk::ShaderModuleCreateInfo(
            {}, shader_words.size_bytes(), shader_words.data()));
      });
}

std::shared_ptr<const VulkanComputePipelineResources>
VulkanRuntime::acquire_compute_pipeline(
    const VulkanKernelIdentity &kernel, VulkanComputePipelineVariant variant,
    std::span<const std::uint32_t> shader_words,
    std::uint32_t storage_buffer_descriptors, std::uint32_t push_constant_bytes,
    std::uint32_t compiled_kernel_parameter,
    std::span<const VulkanComputeSpecializationConstant>
        specialization_constants,
    std::uint32_t fixed_storage_descriptors) {
  std::vector<std::uint32_t> descriptor_counts(storage_buffer_descriptors, 1);
  return acquire_compute_pipeline(
      kernel, variant, shader_words, descriptor_counts, push_constant_bytes,
      compiled_kernel_parameter, specialization_constants,
      fixed_storage_descriptors);
}

std::shared_ptr<const VulkanComputePipelineResources>
VulkanRuntime::acquire_compute_pipeline(
    const VulkanKernelIdentity &kernel, VulkanComputePipelineVariant variant,
    std::span<const std::uint32_t> shader_words,
    std::span<const std::uint32_t> storage_buffer_descriptor_counts,
    std::uint32_t push_constant_bytes, std::uint32_t compiled_kernel_parameter,
    std::span<const VulkanComputeSpecializationConstant>
        specialization_constants,
    std::uint32_t fixed_storage_descriptors) {
  validate_vulkan_kernel_identity(kernel);
  const auto variant_value = static_cast<std::uint32_t>(variant);
  const auto activation_variant =
      variant_value >= static_cast<std::uint32_t>(
                           VulkanComputePipelineVariant::ActivationBegin) &&
      variant_value <= static_cast<std::uint32_t>(
                           VulkanComputePipelineVariant::ActivationEnd);
  const auto invocation_activation_variant =
      variant_value >=
          static_cast<std::uint32_t>(
              VulkanComputePipelineVariant::InvocationActivationBegin) &&
      variant_value <=
          static_cast<std::uint32_t>(
              VulkanComputePipelineVariant::InvocationActivationEnd);
  const auto fixed_invocation_activation_variant =
      variant_value >= static_cast<std::uint32_t>(
                           VulkanComputePipelineVariant::FixedInvocationActivationBegin) &&
      variant_value <= static_cast<std::uint32_t>(
                           VulkanComputePipelineVariant::FixedInvocationActivationEnd);
  const bool fixed_direct_activation_variant =
      variant_value >= static_cast<std::uint32_t>(
                           VulkanComputePipelineVariant::FixedDirectActivationBegin) &&
      variant_value <= static_cast<std::uint32_t>(
                           VulkanComputePipelineVariant::FixedDirectActivationEnd);
  const bool history_checkpoint_variant =
      variant == VulkanComputePipelineVariant::InvocationHistoryCheckpoint &&
      (kernel.id() == VulkanKernelId::Float32CausalDepthwiseConv1d ||
       kernel.id() == VulkanKernelId::Float32GatedDeltaRule ||
       kernel.id() == VulkanKernelId::Float32Qwen4PoolKeys);
  if (!history_checkpoint_variant && !activation_variant &&
      !invocation_activation_variant &&
      !fixed_invocation_activation_variant && !fixed_direct_activation_variant &&
      variant != VulkanComputePipelineVariant::Canonical &&
      variant != VulkanComputePipelineVariant::PagedAttentionDispatch &&
      (kernel.id() != VulkanKernelId::Float32Argmax ||
       (variant != VulkanComputePipelineVariant::SamplingMaskedArgmax &&
        variant != VulkanComputePipelineVariant::FiniteArgmax)) &&
      (kernel.id() != VulkanKernelId::PreparedFloat32Gemm ||
       variant != VulkanComputePipelineVariant::Float32GemmBias) &&
      (kernel.id() != VulkanKernelId::Bf16WeightFloat32Gemm ||
       variant != VulkanComputePipelineVariant::Bf16GemmBias) &&
      (!is_grouped_int16_kernel(kernel.id()) ||
       (variant != VulkanComputePipelineVariant::GroupedExpertInt16Row8 &&
        variant !=
            VulkanComputePipelineVariant::GroupedExpertInt16Row8Shuffle &&
        variant !=
            VulkanComputePipelineVariant::GroupedExpertInt16Row8Invocation &&
        variant != VulkanComputePipelineVariant::
                       GroupedExpertInt16Row8ShuffleInvocation)))
    throw std::invalid_argument("invalid Vulkan compute pipeline variant");
  const auto descriptor_total =
      std::accumulate(storage_buffer_descriptor_counts.begin(),
                      storage_buffer_descriptor_counts.end(),
                      std::uint64_t{fixed_storage_descriptors});
  if (shader_words.empty() ||
      std::ranges::any_of(storage_buffer_descriptor_counts,
                          [](std::uint32_t count) { return count == 0; }) ||
      push_constant_bytes == 0 ||
      !capability_snapshot_.storage_buffer_descriptor_count_fits(
          descriptor_total) ||
      push_constant_bytes > capability_snapshot_.max_push_constants_size)
    throw std::invalid_argument("invalid Vulkan compute pipeline contract");
  if (!compute_pipeline_cache_state_)
    throw std::logic_error("Vulkan compute pipeline cache is absent");

  if (specialization_constants.size() >
      std::numeric_limits<std::uint32_t>::max() / sizeof(std::uint32_t))
    throw std::length_error("Vulkan specialization data is too large");
  std::vector<VulkanComputeSpecializationConstant> specialization(
      specialization_constants.begin(), specialization_constants.end());
  std::sort(specialization.begin(), specialization.end());
  for (std::size_t i = 1; i < specialization.size(); ++i)
    if (specialization[i - 1].id() == specialization[i].id())
      throw std::invalid_argument(
          "duplicate Vulkan specialization constant ID");

  const ComputePipelineCacheState::Key key{
      kernel.id(),
      kernel.revision(),
      static_cast<std::uint32_t>(variant),
      {storage_buffer_descriptor_counts.begin(),
       storage_buffer_descriptor_counts.end()},
      fixed_storage_descriptors,
      push_constant_bytes,
      compiled_kernel_parameter,
      std::move(specialization)};
  {
    std::lock_guard lock(compute_pipeline_cache_state_->mutex);
    if (const auto found = compute_pipeline_cache_state_->values.find(key);
        found != compute_pipeline_cache_state_->values.end()) {
      instrumentation_.compute_pipeline_cache_hit_count.fetch_add(
          1, std::memory_order_relaxed);
      return found->second;
    }
  }
  return compute_pipeline_cache_state_->first_use.run(key, [&] {
    // A just-completed creator may have published before this caller entered
    // the per-key gate; recheck without extending the cache critical section.
    {
      std::lock_guard lock(compute_pipeline_cache_state_->mutex);
      if (const auto found = compute_pipeline_cache_state_->values.find(key);
          found != compute_pipeline_cache_state_->values.end()) {
        instrumentation_.compute_pipeline_cache_hit_count.fetch_add(
            1, std::memory_order_relaxed);
        return found->second;
      }
    }
    auto resources = std::make_shared<VulkanComputePipelineResources>();
    resources->shader_ = create_compute_shader_module(shader_words);
    std::vector<vk::DescriptorSetLayoutBinding> bindings;
    bindings.reserve(storage_buffer_descriptor_counts.size());
    for (std::uint32_t index = 0;
         index < storage_buffer_descriptor_counts.size(); ++index)
      bindings.emplace_back(index, vk::DescriptorType::eStorageBuffer,
                            storage_buffer_descriptor_counts[index],
                            vk::ShaderStageFlagBits::eCompute);
    std::array<vk::DescriptorSetLayout, 2> set_layouts{};
    std::size_t set_layout_count = 0;
    if (!bindings.empty()) {
      resources->descriptor_layout_ = device_->createDescriptorSetLayoutUnique(
          vk::DescriptorSetLayoutCreateInfo({}, bindings));
      set_layouts[set_layout_count++] = *resources->descriptor_layout_;
    }
    if (fixed_storage_descriptors) {
      const vk::DescriptorSetLayoutBinding fixed_binding(
          0, vk::DescriptorType::eStorageBuffer, fixed_storage_descriptors,
          vk::ShaderStageFlagBits::eCompute);
      resources->fixed_storage_descriptor_layout_ =
          device_->createDescriptorSetLayoutUnique(
              vk::DescriptorSetLayoutCreateInfo({}, fixed_binding));
      set_layouts[set_layout_count++] =
          *resources->fixed_storage_descriptor_layout_;
    }
    const vk::PushConstantRange push_range(vk::ShaderStageFlagBits::eCompute, 0,
                                           push_constant_bytes);
    resources->pipeline_layout_ =
        device_->createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo(
            {}, static_cast<std::uint32_t>(set_layout_count),
            set_layouts.data(), 1, &push_range));
    std::vector<vk::SpecializationMapEntry> specialization_entries;
    std::vector<std::uint32_t> specialization_values;
    specialization_entries.reserve(key.specialization_constants.size());
    specialization_values.reserve(key.specialization_constants.size());
    for (const auto &constant : key.specialization_constants) {
      specialization_entries.emplace_back(
          constant.id(),
          static_cast<std::uint32_t>(specialization_values.size() *
                                     sizeof(std::uint32_t)),
          sizeof(std::uint32_t));
      specialization_values.push_back(constant.value());
    }
    const vk::SpecializationInfo specialization_info(
        specialization_entries.size(), specialization_entries.data(),
        specialization_values.size() * sizeof(std::uint32_t),
        specialization_values.data());
    const vk::PipelineShaderStageCreateInfo stage(
        {}, vk::ShaderStageFlagBits::eCompute, *resources->shader_, "main",
        specialization_entries.empty() ? nullptr : &specialization_info);
    auto pipeline_result = startup_vulkan_call("vkCreateComputePipelines",
        place_.device_id, runtime_identity_, 0, [&] {
          return device_->createComputePipelineUnique({},
              vk::ComputePipelineCreateInfo({}, stage, *resources->pipeline_layout_));
        });
    if (pipeline_result.result != vk::Result::eSuccess)
      throw std::runtime_error(
          "failed to create cached Vulkan compute pipeline");
    resources->pipeline_ = std::move(pipeline_result.value);
    {
      std::lock_guard lock(compute_pipeline_cache_state_->mutex);
      compute_pipeline_cache_state_->values.emplace(key, resources);
    }
    instrumentation_.compute_pipeline_creation_count.fetch_add(
        1, std::memory_order_relaxed);
    return ComputePipelineCacheState::Result{resources};
  });
}

std::size_t VulkanRuntime::cached_compute_pipeline_count() const noexcept {
  if (!compute_pipeline_cache_state_)
    return 0;
  std::lock_guard lock(compute_pipeline_cache_state_->mutex);
  return compute_pipeline_cache_state_->values.size();
}

// Resolves the immutable selected-device identity once; later tuning keys
// borrow it without a driver query or a shared preparation-cache lock.
const std::array<std::uint8_t, VK_UUID_SIZE> &
VulkanRuntime::device_uuid() const {
  std::call_once(device_uuid_once_, [this] {
    device_uuid_ = query_vulkan_device_uuid(physical_device_);
    device_uuid_query_count_.fetch_add(1, std::memory_order_relaxed);
  });
  return device_uuid_;
}

std::string_view VulkanRuntime::physical_device_name() const noexcept {
  return physical_budget_ ? std::string_view(physical_budget_->device_name)
                          : std::string_view{};
}

std::uint64_t VulkanRuntime::physical_device_identity() const noexcept {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
      static_cast<VkPhysicalDevice>(physical_device_)));
}

std::uint64_t VulkanRuntime::logical_device_identity() const noexcept {
  return static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(static_cast<VkDevice>(*device_)));
}

std::vector<VulkanTimingAggregateSnapshot>
VulkanRuntime::timing_snapshot() const {
  return timing_state_->aggregates.snapshot();
}

void VulkanRuntime::record_retained_dispatch_timing(
    std::size_t aggregate_slot, std::uint64_t elapsed_ticks) noexcept {
  timing_state_->aggregates.record_retained_timing(
      aggregate_slot, elapsed_ticks,
      vulkan_timestamp_mask(capability_snapshot_.timestamp_valid_bits));
}

void VulkanRuntime::record_diagnostic_unowned_kernel_timing(
    VulkanKernelId kernel, std::uint64_t elapsed_ticks) {
  const auto slot = prepare_timing_aggregate(vulkan_kernel_identity(kernel));
  record_dispatch_submission(slot, true);
  record_dispatch_timing(slot, elapsed_ticks);
}

std::size_t VulkanRuntime::timestamp_query_pair_capacity() const noexcept {
  std::lock_guard lock(timing_state_->mutex);
  return timing_state_->query_slots.size();
}

void VulkanRuntime::ensure_timestamp_query_pair_capacity(
    std::size_t required) {
  if (timing_mode_ != VulkanTimingMode::EnabledIfSupported ||
      capability_snapshot_.timestamp_availability !=
          VulkanTimestampAvailability::Supported)
    return;
  {
    std::lock_guard lock(timing_state_->mutex);
    if (required <= timing_state_->query_slots.size())
      return;
  }
  const auto query_count = checked::try_multiply(required, std::size_t{2});
  if (!query_count)
    throw std::overflow_error("Vulkan timestamp query capacity overflow");
  const auto narrowed =
      checked::try_narrow<std::uint32_t>(query_count.value());
  if (!narrowed)
    throw std::overflow_error("Vulkan timestamp query capacity overflow");
  std::vector<TimingState::QuerySlot> slots(required);
  for (std::size_t index = 0; index < slots.size(); ++index)
    slots[index].next_free = index + 1;
  auto pool = device_->createQueryPoolUnique(
      vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp,
                              narrowed.value()));
  std::lock_guard lock(timing_state_->mutex);
  if (required <= timing_state_->query_slots.size())
    return;
  if (timing_state_->live_queries ||
      timing_state_->deferred_query_reservations)
    throw std::runtime_error(
        "Vulkan diagnostic query pool cannot grow with live queries");
  timing_state_->query_slots.swap(slots);
  timing_state_->query_pool = std::move(pool);
  timing_state_->free_query = 0;
}

std::uint64_t VulkanRuntime::next_command_generation() noexcept {
  std::lock_guard lock(timing_state_->mutex);
  if (timing_state_->next_command_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("Vulkan runtime invariant");
  return timing_state_->next_command_generation++;
}

bool VulkanRuntime::try_reserve_timestamp_query(
    std::size_t &slot_index, std::uint64_t &generation,
    const VulkanTimestampQueryIdentity &identity) noexcept {
  if (identity.command_generation == 0 || identity.operation_sequence == 0 ||
      identity.operation.stable_id == 0 || identity.operation.revision == 0)
    process_fatal_invariant("Vulkan runtime invariant");
  std::lock_guard lock(timing_state_->mutex);
  if (timing_state_->live_queries +
          timing_state_->deferred_query_reservations >=
      timing_state_->query_slots.size()) {
    std::fprintf(stderr,
                 "Vulkan timestamp query capacity exhausted: runtime=%llu "
                 "capacity=%zu live=%zu deferred=%zu command_generation=%llu "
                 "operation=%u\n",
                 static_cast<unsigned long long>(runtime_identity_),
                 timing_state_->query_slots.size(), timing_state_->live_queries,
                 timing_state_->deferred_query_reservations,
                 static_cast<unsigned long long>(identity.command_generation),
                 identity.operation.stable_id);
    return false;
  }
  return timing_state_->claim_query_locked(slot_index, generation, identity);
}

void VulkanRuntime::defer_timestamp_query(
    std::size_t slot_index, std::uint64_t generation,
    const VulkanTimestampQueryIdentity &identity) noexcept {
  std::lock_guard lock(timing_state_->mutex);
  timing_state_->release_query_locked(slot_index, generation, identity);
  ++timing_state_->deferred_query_reservations;
}

bool VulkanRuntime::claim_deferred_timestamp_query(
    std::size_t &slot_index, std::uint64_t &generation,
    const VulkanTimestampQueryIdentity &identity) noexcept {
  std::lock_guard lock(timing_state_->mutex);
  if (timing_state_->deferred_query_reservations == 0)
    process_fatal_invariant("Vulkan runtime invariant");
  if (!timing_state_->claim_query_locked(slot_index, generation, identity))
    return false;
  --timing_state_->deferred_query_reservations;
  return true;
}

void VulkanRuntime::release_deferred_timestamp_query() noexcept {
  std::lock_guard lock(timing_state_->mutex);
  if (timing_state_->deferred_query_reservations == 0)
    process_fatal_invariant("Vulkan runtime invariant");
  --timing_state_->deferred_query_reservations;
}

void VulkanRuntime::release_timestamp_query(
    std::size_t slot_index, std::uint64_t generation,
    const VulkanTimestampQueryIdentity &identity) noexcept {
  std::lock_guard lock(timing_state_->mutex);
  timing_state_->release_query_locked(slot_index, generation, identity);
}

std::uint64_t VulkanRuntime::take_device_operation_sequence() noexcept {
  std::lock_guard lock(timing_state_->mutex);
  if (timing_state_->next_device_operation_sequence ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("Vulkan runtime invariant");
  return timing_state_->next_device_operation_sequence++;
}

std::size_t
VulkanRuntime::prepare_timing_aggregate(const VulkanKernelIdentity &kernel) {
  return timing_state_->aggregates.prepare_at(
      {runtime_identity_, place_, kernel.id(), kernel.revision()},
      capability_snapshot_.timestamp_period,
      static_cast<std::size_t>(kernel.id()) - 1);
}

void VulkanRuntime::record_dispatch_submission(std::size_t aggregate_slot,
                                               bool timing_expected) noexcept {
  timing_state_->aggregates.record_submission(aggregate_slot, timing_expected);
}

void VulkanRuntime::record_dispatch_timing(
    std::size_t aggregate_slot, std::uint64_t elapsed_ticks) noexcept {
  timing_state_->aggregates.record_timing(
      aggregate_slot, elapsed_ticks,
      vulkan_timestamp_mask(capability_snapshot_.timestamp_valid_bits));
}

void VulkanRuntime::validate_dispatch_aggregate(
    std::size_t aggregate_slot,
    const VulkanKernelIdentity &kernel) const noexcept {
  timing_state_->aggregates.validate_slot(
      aggregate_slot,
      {runtime_identity_, place_, kernel.id(), kernel.revision()});
}

vk::QueryPool VulkanRuntime::timestamp_query_pool() const noexcept {
  if (!timing_state_->query_pool)
    process_fatal_invariant("Vulkan runtime invariant");
  return *timing_state_->query_pool;
}

uint32_t
VulkanRuntime::find_memory_type(uint32_t type_filter,
                                vk::MemoryPropertyFlags properties) const {
  auto mem_props = physical_device_.getMemoryProperties();
  std::optional<std::uint32_t> device_local_fallback;
  std::optional<std::uint32_t> uncached_host_fallback;
  for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
    const auto flags = mem_props.memoryTypes[i].propertyFlags;
    if (!(type_filter & (1 << i)) || (flags & properties) != properties)
      continue;
    // A discrete device may expose its BAR-mapped VRAM before its system-RAM
    // upload heap. Staging requests did not ask for device-local memory, so
    // preserve scarce resident-weight VRAM by preferring a non-device-local
    // coherent type. Integrated devices legitimately fall back to their one
    // unified device-local/host-visible heap.
    if (!(properties & vk::MemoryPropertyFlagBits::eDeviceLocal) &&
        (flags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
      if (!device_local_fallback)
        device_local_fallback = i;
      continue;
    }
    // Serving staging is bidirectional: CPU publication reads it after GPU
    // copies. Coherence alone may select write-combined system memory, whose
    // CPU reads are very slow. Prefer cached system RAM when the buffer permits
    // it, without consuming BAR VRAM or requiring HOST_CACHED for admission.
    // Explicit device-local requests retain their original ordering.
    if (!(properties & vk::MemoryPropertyFlagBits::eDeviceLocal) &&
        (properties & vk::MemoryPropertyFlagBits::eHostVisible) &&
        !(flags & vk::MemoryPropertyFlagBits::eHostCached)) {
      if (!uncached_host_fallback)
        uncached_host_fallback = i;
      continue;
    }
    return i;
  }
  if (uncached_host_fallback)
    return *uncached_host_fallback;
  if (device_local_fallback)
    return *device_local_fallback;
  throw std::runtime_error("failed to find suitable memory type!");
}

std::vector<std::uint32_t> order_vulkan_memory_type_candidates(
    std::uint32_t type_filter,
    std::span<const vk::MemoryPropertyFlags> memory_type_properties,
    std::span<const VulkanMemoryTypePreference> preferences) {
  std::vector<std::uint32_t> result;
  result.reserve(memory_type_properties.size());
  for (const auto &preference : preferences) {
    for (std::size_t index = 0; index < memory_type_properties.size();
         ++index) {
      const auto narrowed = checked::try_narrow<std::uint32_t>(index);
      if (!narrowed || narrowed.value() >= 32 ||
          !(type_filter & (std::uint32_t{1} << narrowed.value())))
        continue;
      const auto properties = memory_type_properties[index];
      if ((properties & preference.required) != preference.required ||
          (properties & preference.forbidden) ||
          std::find(result.begin(), result.end(), narrowed.value()) !=
              result.end())
        continue;
      result.push_back(narrowed.value());
    }
  }
  return result;
}

vk::MemoryPropertyFlags
VulkanRuntime::memory_type_properties(uint32_t index) const {
  const auto properties = physical_device_.getMemoryProperties();
  if (index >= properties.memoryTypeCount)
    throw std::runtime_error("VulkanRuntime: memory type index is invalid");
  return properties.memoryTypes[index].propertyFlags;
}

std::uint64_t VulkanRuntime::buffer_allocation_requirement_bytes(
    vk::DeviceSize size, vk::BufferUsageFlags usage) const {
  return buffer_allocation_requirement(size, usage).bytes;
}

VulkanBufferAllocationRequirement VulkanRuntime::buffer_allocation_requirement(
    vk::DeviceSize size, vk::BufferUsageFlags usage,
    vk::MemoryPropertyFlags properties) const {
  usage = addressable_buffer_usage(usage);
  const auto physical_size = physical_buffer_size(size, usage);
  validate_buffer_create_size(physical_size);
  const auto cache = startup_cache_.lock();
  nlohmann::json key;
  vk::MemoryRequirements requirement;
  std::optional<std::uint32_t> cached_memory_type;
  if (cache) {
    key = {{"device", device_uuid()}, {"driver", capability_snapshot_.driver_version},
           {"size", physical_size}, {"usage", static_cast<VkBufferUsageFlags>(usage)}};
    if (const auto record = cache->find("buffer-requirement", key);
        record && record->is_array() && record->size() == 2 &&
        (*record)[0].is_number_unsigned() && (*record)[1].is_number_unsigned()) {
      const auto cached_size = (*record)[0].get<std::uint64_t>();
      const auto type_bits = checked::try_narrow<std::uint32_t>((*record)[1].get<std::uint64_t>());
      if (cached_size >= physical_size && type_bits && type_bits.value()) {
        try {
          cached_memory_type = find_memory_type(type_bits.value(), properties);
          requirement.size = cached_size;
          cache->reused();
        } catch (const std::runtime_error &) {
          emit_diagnostic_printf("VULKAN_STARTUP_CACHE event=invalid_memory_type\n");
        }
      }
    }
  }
  if (!cached_memory_type) {
    const auto probe = startup_vulkan_call("vkCreateBuffer.requirement-probe",
        place_.device_id, runtime_identity_, physical_size, [&] {
          return device_->createBufferUnique(vk::BufferCreateInfo({}, physical_size, usage));
        });
    requirement = startup_vulkan_call("vkGetBufferMemoryRequirements",
        place_.device_id, runtime_identity_, physical_size,
        [&] { return device_->getBufferMemoryRequirements(*probe); });
    if (cache)
      cache->store("buffer-requirement", key,
                   nlohmann::json::array({requirement.size, requirement.memoryTypeBits}));
  }
  const auto represented = checked::try_narrow<std::uint64_t>(requirement.size);
  if (!represented)
    throw std::overflow_error("Vulkan buffer requirement exceeds uint64");
  const auto memory_type = cached_memory_type ? *cached_memory_type :
      find_memory_type(requirement.memoryTypeBits, properties);
  const auto heap = memory_type_heap_indices_[memory_type];
  if (heap >= VK_MAX_MEMORY_HEAPS || !memory_heap_capacities_[heap])
    throw std::runtime_error("Vulkan buffer selected an invalid physical heap");
  const auto selected_properties = memory_type_properties(memory_type);
  std::uint64_t heap_capacity = 0;
  {
    std::lock_guard lock(physical_budget_->mutex);
    heap_capacity = physical_budget_->allocation_capacity(heap);
  }
  return {represented.value(), heap, heap_capacity,
          static_cast<bool>(selected_properties &
                            vk::MemoryPropertyFlagBits::eDeviceLocal),
          static_cast<bool>(selected_properties &
                            vk::MemoryPropertyFlagBits::eHostVisible)};
}

void VulkanRuntime::validate_buffer_create_size(vk::DeviceSize bytes) const {
  if (!bytes)
    throw std::invalid_argument("Vulkan buffer size is zero");
  if (capability_snapshot_.max_buffer_size &&
      bytes > capability_snapshot_.max_buffer_size)
    throw std::length_error("Vulkan buffer exceeds selected device maxBufferSize");
}

VulkanDeviceBuffer VulkanRuntime::create_buffer(
    vk::DeviceSize size, vk::BufferUsageFlags usage,
    vk::MemoryPropertyFlags properties, bool force_staging,
    VulkanBufferMappingMode mapping_mode, vulformer::SourceLocation origin) {
  return VulkanDeviceBuffer(shared_from_this(), size, usage, properties,
                            force_staging, mapping_mode, nullptr, origin);
}

// The caller's retained reservation is the only source of budget credit for
// this device-local allocation; unrelated allocations cannot borrow it.
VulkanDeviceBuffer VulkanRuntime::create_reserved_device_local_buffer(
    vk::DeviceSize size, vk::BufferUsageFlags usage,
    VulkanFutureDeviceAllocationReservation &future,
    vulformer::SourceLocation origin) {
  return create_reserved_buffer(size, usage,
                                vk::MemoryPropertyFlagBits::eDeviceLocal,
                                future, false, origin);
}

VulkanDeviceBuffer VulkanRuntime::create_reserved_buffer(
    vk::DeviceSize size, vk::BufferUsageFlags usage,
    vk::MemoryPropertyFlags properties,
    VulkanFutureDeviceAllocationReservation &future, bool force_staging,
    vulformer::SourceLocation origin) {
  if (!future.belongs_to(this))
    throw std::invalid_argument(
        "Vulkan allocation reservation runtime mismatch");
  return VulkanDeviceBuffer(shared_from_this(), size, usage, properties,
                            force_staging, VulkanBufferMappingMode::Unmapped,
                            &future, origin);
}

VulkanDeviceBuffer VulkanRuntime::try_create_host_arena_segment(
    vk::DeviceSize bytes, SourceLocation origin) {
  const auto usage = addressable_buffer_usage(vk::BufferUsageFlagBits::eStorageBuffer |
      vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst);
  const auto physical = physical_buffer_size(bytes, usage);
  validate_buffer_create_size(physical);
  const auto probe = device_->createBufferUnique(vk::BufferCreateInfo({}, physical, usage));
  const auto requirements = device_->getBufferMemoryRequirements(*probe);
  const auto memory = physical_device_.getMemoryProperties();
  auto mask = requirements.memoryTypeBits;
  for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto &type = memory.memoryTypes[i];
    if ((type.propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal) ||
        (memory.memoryHeaps[type.heapIndex].flags & vk::MemoryHeapFlagBits::eDeviceLocal))
      mask &= ~(std::uint32_t{1} << i);
  }
  constexpr auto host = vk::MemoryPropertyFlagBits::eHostVisible |
                        vk::MemoryPropertyFlagBits::eHostCoherent;
  for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    if ((memory.memoryTypes[i].propertyFlags & host) != host)
      mask &= ~(std::uint32_t{1} << i);
  }
  if (!mask)
    return {};
  // Pin the exact type through allocation. Do not let a general preference
  // search spend the device heap when a system-memory allocation fails.
  return VulkanDeviceBuffer(shared_from_this(), bytes, usage, find_memory_type(mask, host),
                            VulkanBufferMappingMode::Persistent, origin);
}

VulkanDeviceBuffer VulkanRuntime::create_buffer_with_memory_type_preferences(
    vk::DeviceSize size, vk::BufferUsageFlags usage,
    std::span<const VulkanMemoryTypePreference> preferences,
    VulkanBufferMappingMode mapping_mode, vulformer::SourceLocation origin) {
  usage = addressable_buffer_usage(usage);
  const auto physical_size = physical_buffer_size(size, usage);
  validate_buffer_create_size(physical_size);
  const auto probe = startup_vulkan_call("vkCreateBuffer.requirement-probe",
      place_.device_id, runtime_identity_, physical_size, [&] {
        return device_->createBufferUnique(vk::BufferCreateInfo({}, physical_size, usage));
      });
  const auto requirements = device_->getBufferMemoryRequirements(*probe);
  const auto properties = physical_device_.getMemoryProperties();
  std::vector<vk::MemoryPropertyFlags> type_properties;
  type_properties.reserve(properties.memoryTypeCount);
  for (std::uint32_t index = 0; index < properties.memoryTypeCount; ++index)
    type_properties.push_back(properties.memoryTypes[index].propertyFlags);
  const auto candidates = order_vulkan_memory_type_candidates(
      requirements.memoryTypeBits, type_properties, preferences);
  std::exception_ptr last_failure;
  for (const auto memory_type : candidates) {
    try {
      return VulkanDeviceBuffer(shared_from_this(), size, usage, memory_type,
                                mapping_mode, origin);
    } catch (...) {
      last_failure = std::current_exception();
    }
  }
  if (last_failure)
    std::rethrow_exception(last_failure);
  throw VulkanMemoryTypeUnavailable("failed to find suitable memory type!");
}

// --- Internal Accessor ---

std::shared_ptr<VulkanRuntime>
get_vulkan_runtime_for_place(const Place &place) {
  static std::mutex mutex;
  static std::map<int, std::weak_ptr<VulkanRuntime>> runtimes;

  if (!place.is_gpu() || !place.is_local_only()) {
    throw std::runtime_error(
        "get_vulkan_runtime_for_place: place must be local GPU");
  }

  if (place.device_id < 0)
    throw std::runtime_error(
        "get_vulkan_runtime_for_place: device index must be nonnegative");

  std::lock_guard<std::mutex> lock(mutex);
  auto it = runtimes.find(place.device_id);
  if (it != runtimes.end()) {
    if (auto shared = it->second.lock()) {
      return shared;
    }
  }

  auto shared = std::make_shared<VulkanRuntime>(place.device_id);
  runtimes[place.device_id] = shared;
  return shared;
}

} // namespace vulformer

#endif // VULFORMER_ENABLE_VULKAN
