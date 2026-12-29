#pragma once

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/diagnostic_timing/vulkan_device_operation.hpp"
#include "execution/physical_operation/vulkan_compute_profile.hpp"
#include "execution/vulkan_provider/vulkan_kernel_identity.hpp"
#include "place.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace vulformer {

VulkanTimestampAvailability classify_vulkan_timestamp_capability(
    std::uint32_t valid_bits, float timestamp_period,
    bool timestamp_compute_and_graphics) noexcept;
void validate_enabled_vulkan_timestamp_capability(
    const VulkanComputeCapabilitySnapshot &capability);
std::uint64_t vulkan_timestamp_mask(std::uint32_t valid_bits);
std::uint64_t vulkan_elapsed_timestamp_ticks(std::uint64_t start,
                                             std::uint64_t end,
                                             std::uint32_t valid_bits);
double vulkan_timestamp_nanoseconds(std::uint64_t elapsed_ticks,
                                    float timestamp_period);

// Waits for one submitted fence and records whether the coordinating thread
// actually blocked plus the physical work covered by that synchronization.
#ifdef VULFORMER_ENABLE_VULKAN
vk::Result wait_for_vulkan_fence(vk::Device device, vk::Fence fence,
                                 std::uint64_t runtime_identity,
                                 ExecutionDiagnosticFenceRole role,
                                 std::uint64_t covered_operations,
                                 std::uint64_t cohort_members);
#endif

struct VulkanTimingAggregateKey {
  std::uint64_t runtime_identity = 0;
  Place device = Place::local_gpu(0);
  VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
  std::uint32_t kernel_revision = 0;

  bool operator==(const VulkanTimingAggregateKey &) const = default;
};

struct VulkanTimestampQueryIdentity {
  std::uint64_t command_generation = 0;
  std::uint64_t operation_sequence = 0;
  VulkanDeviceOperationIdentity operation;

  bool operator==(const VulkanTimestampQueryIdentity &) const = default;
};

struct VulkanTimingAggregateSnapshot {
  VulkanTimingAggregateKey key;
  std::uint64_t submitted_dispatches = 0;
  std::uint64_t timed_dispatches = 0;
  std::uint64_t untimed_dispatches = 0;
  std::uint64_t pending_timing_results = 0;
  std::uint64_t total_elapsed_ticks = 0;
  // Diagnostic capture is a bounded window; lifetime totals also include
  // setup, tuning and warmup dispatches.
  std::uint64_t capture_epoch = 0;
  std::uint64_t captured_submissions = 0;
  std::uint64_t captured_dispatches = 0;
  std::uint64_t captured_elapsed_ticks = 0;
  std::uint64_t minimum_elapsed_ticks = 0;
  std::uint64_t maximum_elapsed_ticks = 0;
  float timestamp_period = 0.0f;

  double total_nanoseconds() const;
  double average_nanoseconds() const;
};

class VulkanTimingAggregateOwner {
public:
  explicit VulkanTimingAggregateOwner(std::size_t capacity);

  std::size_t prepare(const VulkanTimingAggregateKey &key,
                      float timestamp_period);
  std::size_t prepare_at(const VulkanTimingAggregateKey &key,
                         float timestamp_period, std::size_t slot);
  void record_submission(std::size_t slot, bool timing_expected) noexcept;
  void record_timing(std::size_t slot, std::uint64_t elapsed_ticks,
                     std::uint64_t tick_mask = UINT64_MAX) noexcept;
  // A retained command first records its logical submission without an
  // ordinary query slot. Its covering completion upgrades that observation
  // when the command's diagnostic query pair is read back.
  void record_retained_timing(std::size_t slot, std::uint64_t elapsed_ticks,
                              std::uint64_t tick_mask = UINT64_MAX) noexcept;
  void validate_slot(std::size_t slot,
                     const VulkanTimingAggregateKey &key) const noexcept;
  std::vector<VulkanTimingAggregateSnapshot> snapshot() const;
  std::size_t capacity() const noexcept { return entries_.size(); }

private:
  struct Entry {
    std::optional<VulkanTimingAggregateSnapshot> value;
  };

  mutable std::mutex mutex_;
  std::vector<Entry> entries_;
};

} // namespace vulformer
