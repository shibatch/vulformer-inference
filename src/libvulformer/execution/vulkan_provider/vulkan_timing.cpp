#include "core/source_location.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include "execution/diagnostic_timing/device_clock_sample.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

[[noreturn]] void
timing_invariant_fault(const vulformer::SourceLocation location =
                           vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("Vulkan timing", location);
}

void increment(std::uint64_t &value) noexcept {
  if (value == std::numeric_limits<std::uint64_t>::max())
    timing_invariant_fault();
  ++value;
}

bool prepare_kernel_capture(VulkanTimingAggregateSnapshot &value) noexcept {
  const auto epoch = execution_diagnostic_capture_epoch();
  if (!epoch)
    return false;
  if (value.capture_epoch != epoch) {
    value.capture_epoch = epoch;
    value.captured_submissions = 0;
    value.captured_dispatches = 0;
    value.captured_elapsed_ticks = 0;
  }
  return true;
}

void capture_kernel_time(VulkanTimingAggregateSnapshot &value,
                         std::uint64_t elapsed_ticks) noexcept {
  if (!prepare_kernel_capture(value))
    return;
  if (elapsed_ticks > std::numeric_limits<std::uint64_t>::max() -
                          value.captured_elapsed_ticks)
    timing_invariant_fault();
  increment(value.captured_dispatches);
  value.captured_elapsed_ticks += elapsed_ticks;
}

} // namespace

VulkanTimestampAvailability
classify_vulkan_timestamp_capability(std::uint32_t valid_bits,
                                     float timestamp_period, bool) noexcept {
  return valid_bits >= 1 && valid_bits <= 64 &&
                 std::isfinite(timestamp_period) && timestamp_period > 0.0f
             ? VulkanTimestampAvailability::Supported
             : VulkanTimestampAvailability::Unsupported;
}

void validate_enabled_vulkan_timestamp_capability(
    const VulkanComputeCapabilitySnapshot &capability) {
  if (capability.timestamp_availability !=
          VulkanTimestampAvailability::Supported ||
      classify_vulkan_timestamp_capability(
          capability.timestamp_valid_bits, capability.timestamp_period,
          capability.timestamp_compute_and_graphics) !=
          VulkanTimestampAvailability::Supported)
    throw std::invalid_argument(
        "Vulkan timestamp timing is unavailable on the selected queue");
}

std::uint64_t vulkan_timestamp_mask(std::uint32_t valid_bits) {
  if (valid_bits == 0 || valid_bits > 64)
    throw std::invalid_argument("invalid Vulkan timestamp valid-bit count");
  if (valid_bits == 64)
    return std::numeric_limits<std::uint64_t>::max();
  return (std::uint64_t{1} << valid_bits) - 1;
}

std::uint64_t vulkan_elapsed_timestamp_ticks(std::uint64_t start,
                                             std::uint64_t end,
                                             std::uint32_t valid_bits) {
  const auto mask = vulkan_timestamp_mask(valid_bits);
  return ((end & mask) - (start & mask)) & mask;
}

double vulkan_timestamp_nanoseconds(std::uint64_t elapsed_ticks,
                                    float timestamp_period) {
  if (!std::isfinite(timestamp_period) || timestamp_period <= 0.0f)
    throw std::invalid_argument("invalid Vulkan timestamp period");
  const long double value = static_cast<long double>(elapsed_ticks) *
                            static_cast<long double>(timestamp_period);
  if (!std::isfinite(value) ||
      value > static_cast<long double>(std::numeric_limits<double>::max()))
    throw std::overflow_error("Vulkan timestamp nanoseconds overflow");
  return static_cast<double>(value);
}

#ifdef VULFORMER_ENABLE_VULKAN
vk::Result wait_for_vulkan_fence(vk::Device device, vk::Fence fence,
                                 std::uint64_t runtime_identity,
                                 ExecutionDiagnosticFenceRole role,
                                 std::uint64_t covered_operations,
                                 std::uint64_t cohort_members) {
  const auto status = device.getFenceStatus(fence);
  if (status != vk::Result::eSuccess && status != vk::Result::eNotReady)
    return status;
  if (!execution_diagnostic_timing_enabled()) {
    // Preserve the wait API's host-side completion semantics without claiming
    // blocked capacity when the fence is already signaled.
    if (status == vk::Result::eSuccess)
      return device.waitForFences(fence, true, UINT64_MAX);
    vk::Result result = vk::Result::eNotReady;
    CpuAsyncExecutionRuntime::blocking_wait_current(
        [] { return false; },
        [&] { result = device.waitForFences(fence, true, UINT64_MAX); });
    return result;
  }
  const auto pipeline = current_execution_diagnostic_pipeline_state();
  const auto started = execution_diagnostic_now_nanoseconds();
  vk::Result result = vk::Result::eNotReady;
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanFenceWait);
    if (status == vk::Result::eSuccess)
      result = device.waitForFences(fence, true, UINT64_MAX);
    else
      CpuAsyncExecutionRuntime::blocking_wait_current(
          [] { return false; },
          [&] { result = device.waitForFences(fence, true, UINT64_MAX); });
  }
  if (result == vk::Result::eSuccess) {
    const auto ended = execution_diagnostic_now_nanoseconds();
    if (ended < started)
      timing_invariant_fault();
    record_execution_diagnostic_fence_wait(
        {runtime_identity, role, status == vk::Result::eSuccess, started, ended,
         ended - started, covered_operations, cohort_members, pipeline});
  }
  return result;
}
#endif

double VulkanTimingAggregateSnapshot::total_nanoseconds() const {
  if (timed_dispatches == 0)
    return 0.0;
  return vulkan_timestamp_nanoseconds(total_elapsed_ticks, timestamp_period);
}

double VulkanTimingAggregateSnapshot::average_nanoseconds() const {
  if (timed_dispatches == 0)
    return 0.0;
  return total_nanoseconds() / static_cast<double>(timed_dispatches);
}

VulkanTimingAggregateOwner::VulkanTimingAggregateOwner(std::size_t capacity)
    : entries_(capacity) {
  if (capacity == 0)
    throw std::invalid_argument("Vulkan timing aggregate capacity is zero");
}

std::size_t
VulkanTimingAggregateOwner::prepare(const VulkanTimingAggregateKey &key,
                                    float timestamp_period) {
  if (key.runtime_identity == 0 || !key.device.is_gpu() ||
      !key.device.is_local_only() || key.kernel_revision == 0 ||
      !std::isfinite(timestamp_period) || timestamp_period < 0.0f)
    throw std::invalid_argument("invalid Vulkan timing aggregate key");
  const auto &kernel = vulkan_kernel_identity(key.kernel);
  if (kernel.revision() != key.kernel_revision)
    throw std::invalid_argument("Vulkan timing kernel revision mismatch");
  std::lock_guard lock(mutex_);
  for (std::size_t index = 0; index < entries_.size(); ++index)
    if (entries_[index].value && entries_[index].value->key == key) {
      if (entries_[index].value->timestamp_period != timestamp_period)
        throw std::invalid_argument("Vulkan timing period changed for runtime");
      return index;
    }
  for (std::size_t index = 0; index < entries_.size(); ++index) {
    if (entries_[index].value)
      continue;
    VulkanTimingAggregateSnapshot value;
    value.key = key;
    value.timestamp_period = timestamp_period;
    entries_[index].value.emplace(value);
    return index;
  }
  throw std::length_error("Vulkan timing aggregate capacity exceeded");
}

std::size_t
VulkanTimingAggregateOwner::prepare_at(const VulkanTimingAggregateKey &key,
                                       float timestamp_period,
                                       std::size_t slot) {
  if (key.runtime_identity == 0 || !key.device.is_gpu() ||
      !key.device.is_local_only() || key.kernel_revision == 0 ||
      !std::isfinite(timestamp_period) || timestamp_period < 0.0f)
    throw std::invalid_argument("invalid Vulkan timing aggregate key");
  const auto &kernel = vulkan_kernel_identity(key.kernel);
  if (kernel.revision() != key.kernel_revision)
    throw std::invalid_argument("Vulkan timing kernel revision mismatch");
  std::lock_guard lock(mutex_);
  if (slot >= entries_.size())
    throw std::length_error("Vulkan timing aggregate slot is unavailable");
  if (entries_[slot].value) {
    if (entries_[slot].value->key != key ||
        entries_[slot].value->timestamp_period != timestamp_period)
      throw std::invalid_argument("Vulkan timing aggregate slot mismatch");
    return slot;
  }
  for (const auto &entry : entries_)
    if (entry.value && entry.value->key == key)
      throw std::invalid_argument("Vulkan timing aggregate key slot changed");
  VulkanTimingAggregateSnapshot value;
  value.key = key;
  value.timestamp_period = timestamp_period;
  entries_[slot].value.emplace(value);
  return slot;
}

void VulkanTimingAggregateOwner::record_submission(
    std::size_t slot, bool timing_expected) noexcept {
  std::lock_guard lock(mutex_);
  if (slot >= entries_.size() || !entries_[slot].value)
    timing_invariant_fault();
  auto &value = *entries_[slot].value;
  increment(value.submitted_dispatches);
  if (timing_expected)
    increment(value.pending_timing_results);
  else
    increment(value.untimed_dispatches);
  if (prepare_kernel_capture(value))
    increment(value.captured_submissions);
}

void VulkanTimingAggregateOwner::record_timing(
    std::size_t slot, std::uint64_t elapsed_ticks,
    std::uint64_t tick_mask) noexcept {
  std::lock_guard lock(mutex_);
  if (slot >= entries_.size() || !entries_[slot].value)
    timing_invariant_fault();
  auto &value = *entries_[slot].value;
  if (value.pending_timing_results == 0)
    timing_invariant_fault();
  --value.pending_timing_results;
  if (!usable_device_clock_sample(0, elapsed_ticks, tick_mask,
                                  value.timestamp_period) ||
      elapsed_ticks > UINT64_MAX - value.total_elapsed_ticks) {
    increment(value.untimed_dispatches);
    return;
  }
  increment(value.timed_dispatches);
  value.total_elapsed_ticks += elapsed_ticks;
  capture_kernel_time(value, elapsed_ticks);
  if (value.timed_dispatches == 1) {
    value.minimum_elapsed_ticks = elapsed_ticks;
    value.maximum_elapsed_ticks = elapsed_ticks;
  } else {
    if (elapsed_ticks < value.minimum_elapsed_ticks)
      value.minimum_elapsed_ticks = elapsed_ticks;
    if (elapsed_ticks > value.maximum_elapsed_ticks)
      value.maximum_elapsed_ticks = elapsed_ticks;
  }
  if (execution_diagnostic_timing_enabled()) {
    const auto nanoseconds =
        static_cast<long double>(elapsed_ticks) * value.timestamp_period;
    record_execution_diagnostic_timing(
        ExecutionDiagnosticStage::VulkanDeviceDispatch,
        static_cast<std::uint64_t>(nanoseconds));
  }
}

void VulkanTimingAggregateOwner::record_retained_timing(
    std::size_t slot, std::uint64_t elapsed_ticks,
    std::uint64_t tick_mask) noexcept {
  std::lock_guard lock(mutex_);
  if (slot >= entries_.size() || !entries_[slot].value)
    timing_invariant_fault();
  auto &value = *entries_[slot].value;
  if (!usable_device_clock_sample(0, elapsed_ticks, tick_mask,
                                  value.timestamp_period) ||
      elapsed_ticks > UINT64_MAX - value.total_elapsed_ticks)
    return;
  // A retained command can replay one physical dispatch several times while
  // its logical owner is submitted only once. The query pairs count physical
  // executions, so only consume an untimed logical observation when present.
  if (value.untimed_dispatches)
    --value.untimed_dispatches;
  increment(value.timed_dispatches);
  value.total_elapsed_ticks += elapsed_ticks;
  capture_kernel_time(value, elapsed_ticks);
  if (value.timed_dispatches == 1) {
    value.minimum_elapsed_ticks = elapsed_ticks;
    value.maximum_elapsed_ticks = elapsed_ticks;
  } else {
    value.minimum_elapsed_ticks =
        std::min(value.minimum_elapsed_ticks, elapsed_ticks);
    value.maximum_elapsed_ticks =
        std::max(value.maximum_elapsed_ticks, elapsed_ticks);
  }
  if (execution_diagnostic_timing_enabled()) {
    const auto nanoseconds =
        static_cast<long double>(elapsed_ticks) * value.timestamp_period;
    record_execution_diagnostic_timing(
        ExecutionDiagnosticStage::VulkanDeviceDispatch,
        static_cast<std::uint64_t>(nanoseconds));
  }
}

void VulkanTimingAggregateOwner::validate_slot(
    std::size_t slot, const VulkanTimingAggregateKey &key) const noexcept {
  std::lock_guard lock(mutex_);
  if (slot >= entries_.size() || !entries_[slot].value ||
      entries_[slot].value->key != key)
    timing_invariant_fault();
}

std::vector<VulkanTimingAggregateSnapshot>
VulkanTimingAggregateOwner::snapshot() const {
  std::lock_guard lock(mutex_);
  std::vector<VulkanTimingAggregateSnapshot> result;
  result.reserve(entries_.size());
  for (const auto &entry : entries_)
    if (entry.value)
      result.push_back(*entry.value);
  return result;
}

} // namespace vulformer
