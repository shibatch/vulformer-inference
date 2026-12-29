#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/protocol/model_execution_task_identity.hpp"
#include "execution/vulkan_provider/vulkan_kernel_identity.hpp"
#include "place.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace vulformer {

struct VulkanDispatchWorkgroups {
  std::uint32_t x = 0;
  std::uint32_t y = 0;
  std::uint32_t z = 0;
};

// A retained command may replay a device copy only when every encoded
// operand still names the same allocation and byte range in the same order.
struct VulkanRetainedBufferCopyBinding {
  vk::Buffer source;
  vk::Buffer destination;
  vk::DeviceSize source_offset = 0;
  vk::DeviceSize destination_offset = 0;
  vk::DeviceSize bytes = 0;
  std::uint64_t source_storage_identity = 0;
  std::uint64_t destination_storage_identity = 0;

  template <class Copy>
  explicit VulkanRetainedBufferCopyBinding(const Copy &copy) noexcept
      : source(copy.source), destination(copy.destination),
        source_offset(copy.region.srcOffset),
        destination_offset(copy.region.dstOffset), bytes(copy.region.size),
        source_storage_identity(copy.source_storage_identity),
        destination_storage_identity(copy.destination_storage_identity) {}

  template <class Copy> bool matches(const Copy &copy) const noexcept {
    return source == copy.source && destination == copy.destination &&
           source_offset == copy.region.srcOffset &&
           destination_offset == copy.region.dstOffset &&
           bytes == copy.region.size &&
           source_storage_identity == copy.source_storage_identity &&
           destination_storage_identity == copy.destination_storage_identity;
  }
};

// Describes one prepared primitive's Vulkan work without borrowing its command
// or lifecycle authority. This is not a count of completed host encodings.
struct VulkanRecordedCommandInventory {
  VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
  std::uint32_t kernel_revision = 0;
  VulkanDispatchWorkgroups workgroups;
  std::size_t dispatch_commands = 0;
  std::size_t host_to_device_copies = 0;
  std::size_t device_to_device_copies = 0;
  std::size_t device_to_host_copies = 0;
  std::size_t host_to_device_bytes = 0;
  std::size_t device_to_device_bytes = 0;
  std::size_t device_to_host_bytes = 0;
  std::size_t producer_to_gather_barriers = 0;
  std::size_t producer_to_compute_barriers = 0;
  std::size_t compute_to_transfer_barriers = 0;
};

// Physical dispatch snapshot shared by Float32 stages and sealed attention.
// A retained command may be replayed only when a newly prepared stage has the
// same pipeline, immutable push data and buffer ranges.
struct SingleGpuRetainedFloat32CommandBinding {
  vk::Pipeline pipeline;
  VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
  std::uint32_t kernel_revision = 0;
  VulkanDispatchWorkgroups workgroups;
  std::vector<std::byte> push_constants;
  bool evaluation_owned_fence = false;
  std::vector<VulkanRetainedBufferCopyBinding> pre_copies;
  std::vector<VulkanRetainedBufferCopyBinding> post_copies;
  // Current-frame publication belongs to the primary, not the compute key.
  std::optional<vk::DeviceAddress> primary_invocation_frame;

  // Canonical compute identity borrows this value snapshot, never invocation
  // storage. Copies and the covering fence belong to the primary's identity.
  auto compute_key() const & noexcept {
    return std::tie(pipeline, kernel, kernel_revision,
                    workgroups.x, workgroups.y, workgroups.z, push_constants);
  }
  auto compute_key() const && = delete;

};

struct VulkanDispatchCorrelation {
  std::uint64_t command_generation = 0;
  std::uint64_t request_identity = 0;
  std::uint64_t job_identity = 0;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_identity = 0;
  std::uint64_t request_epoch = 0;
  std::uint64_t physical_claim_identity = 0;
  std::int64_t layer = -1;
  std::size_t packed_rows = 0;
  std::size_t logical_range_begin = 0;
  std::size_t logical_range_end = 0;
  // A composed evaluation graph supplies the only submission fence. Prepared
  // primitives retain their replayable commands but must not consume one
  // fence apiece while that graph is being materialized.
  bool evaluation_owned_fence = false;
};

struct VulkanRecordedDispatch {
  VulkanKernelIdentity kernel;
  std::uint64_t runtime_identity = 0;
  Place device = Place::local_gpu(0);
  std::uint64_t command_generation = 0;
  std::uint64_t dispatch_sequence = 0;
  VulkanDispatchCorrelation correlation;
  VulkanDispatchWorkgroups workgroups;
  VulkanDeviceWorkload workload;
  VulkanDeviceOperationDetail detail;
  std::optional<std::size_t> timestamp_query_slot;
  std::uint64_t timestamp_query_generation = 0;
};

class VulkanRuntime;
class VulkanCommandBufferLease;

// Owns only diagnostic query storage and recorded dispatch metadata. Commands
// may retain this owner independently of invocation/workspace generations.
// Each recorded dispatch resets its own pair; the covering completion alone
// reads selected ranges. Neither operation adds a submission or a GPU wait.
class VulkanRetainedKernelQueries final {
public:
  VulkanRetainedKernelQueries(std::shared_ptr<VulkanRuntime> runtime,
                             std::uint32_t query_capacity);
  std::size_t size() const noexcept { return kernels_.size(); }
  void accumulate_after_completion(std::size_t first, std::size_t count) const;

private:
  void validate_range(std::size_t first, std::size_t count) const;
  std::shared_ptr<VulkanRuntime> runtime_;
  vk::UniqueQueryPool pool_;
  std::uint32_t capacity_ = 0;
  struct Kernel {
    std::size_t aggregate_slot = 0;
    // Split reductions already use completion-owned submission accounting.
    std::optional<VulkanKernelId> unowned;
  };
  std::vector<Kernel> kernels_;
  friend class VulkanRetainedKernelQueryScope;
};

// Brackets retained kernel calls in their executing primary. Cached compute
// bodies have no query writes; only this primary retains the query owner.
class VulkanRetainedKernelQueryScope final {
public:
  explicit VulkanRetainedKernelQueryScope(
      std::shared_ptr<VulkanRetainedKernelQueries> queries);
  // Declare before the primary's host-access guard. Destruction binds the
  // executed query range after that guard releases the command-pool lane.
  static std::unique_ptr<VulkanRetainedKernelQueryScope> for_primary_recording(
      const std::shared_ptr<VulkanRuntime> &runtime,
      VulkanCommandBufferLease &primary, std::size_t maximum_dispatches);
  ~VulkanRetainedKernelQueryScope();
  VulkanRetainedKernelQueryScope(const VulkanRetainedKernelQueryScope &) = delete;
  VulkanRetainedKernelQueryScope &
  operator=(const VulkanRetainedKernelQueryScope &) = delete;

  static VulkanRetainedKernelQueryScope *current() noexcept;
  static void execute_unowned_secondary(vk::CommandBuffer primary,
                                        vk::CommandBuffer secondary,
                                        const VulkanKernelIdentity &kernel);
  void record(vk::CommandBuffer command, const VulkanRecordedDispatch &dispatch,
              std::size_t aggregate_slot,
              vk::CommandBuffer secondary = {});

private:
  std::uint32_t begin_interval(vk::CommandBuffer command,
                               VulkanRetainedKernelQueries::Kernel kernel);
  void end_interval(vk::CommandBuffer command, std::uint32_t first);
  static std::unique_ptr<VulkanRetainedKernelQueryScope> for_recording(
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::size_t maximum_dispatches);
  std::shared_ptr<VulkanRetainedKernelQueries> queries_;
  VulkanRetainedKernelQueryScope *previous_ = nullptr;
  VulkanCommandBufferLease *primary_ = nullptr;
};

enum class VulkanDispatchPrepareStatus {
  Prepared,
  QueryBackpressured,
};

class VulkanRuntime;
class VulkanQueueSubmissionIdentity;
struct QuantizedVulkanGemmTestPeer;

class PreparedVulkanCopyTiming {
public:
  PreparedVulkanCopyTiming() noexcept = default;
  PreparedVulkanCopyTiming(const PreparedVulkanCopyTiming &) = delete;
  PreparedVulkanCopyTiming &
  operator=(const PreparedVulkanCopyTiming &) = delete;
  PreparedVulkanCopyTiming(PreparedVulkanCopyTiming &&) noexcept;
  PreparedVulkanCopyTiming &operator=(PreparedVulkanCopyTiming &&) noexcept;
  ~PreparedVulkanCopyTiming();

  explicit operator bool() const noexcept;
  void encode_begin(vk::CommandBuffer command);
  void encode_end(vk::CommandBuffer command);
  // Re-emits an already encoded timing pair into a covering diagnostic
  // command buffer without changing this operation's submission authority.
  void replay_begin(vk::CommandBuffer command) const;
  void replay_end(vk::CommandBuffer command) const;
  // A retained command owns the physical copy body across logical
  // operations. Drop this operation's non-replayable timestamp claim while
  // advancing its submission lifecycle to the encoded state.
  void adopt_retained_encoding() noexcept;
  // Releases the live query slot while retaining one bounded deferred claim.
  void defer_before_submission() noexcept;
  // Reclaims the retained query authority for the current operation identity.
  bool resume_deferred() noexcept;
  // Rebinds an unsubmitted deferred timing claim to one replacement copy.
  void retarget_deferred(VulkanDeviceOperationIdentity operation,
                         VulkanDeviceOperationDetail detail) noexcept;
  void set_transformer_stage(VulkanTransformerStage stage) noexcept;
  void mark_submitted(
      const VulkanQueueSubmissionIdentity *queue_submission = nullptr) noexcept;
  void consume_after_completion() noexcept;
  void cancel_before_submission() noexcept;

private:
  enum class State {
    Empty,
    Prepared,
    Begun,
    Encoded,
    Deferred,
    Submitted,
    Consumed
  };
  PreparedVulkanCopyTiming(std::shared_ptr<VulkanRuntime> runtime,
                           VulkanDeviceOperationIdentity operation,
                           std::uint64_t command_generation,
                           std::uint64_t operation_sequence,
                           std::optional<std::size_t> query_slot,
                           std::uint64_t query_generation,
                           VulkanDeviceOperationDetail detail) noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  VulkanDeviceOperationIdentity operation_;
  std::uint64_t command_generation_ = 0;
  std::uint64_t operation_sequence_ = 0;
  std::optional<std::size_t> query_slot_;
  std::uint64_t query_generation_ = 0;
  VulkanDeviceOperationDetail detail_;
  ExecutionDiagnosticPipelineState submission_pipeline_;
  std::uint64_t prepared_host_nanoseconds_ = 0;
  std::uint64_t submitted_host_nanoseconds_ = 0;
  std::uint64_t queue_submission_sequence_ = 0;
  std::uint64_t queue_submit_begin_host_nanoseconds_ = 0;
  std::uint64_t queue_submit_end_host_nanoseconds_ = 0;
  std::uint64_t calibration_device_tick_ = 0;
  std::uint64_t calibration_host_nanoseconds_ = 0;
  std::uint64_t calibration_max_deviation_nanoseconds_ = 0;
  std::uint64_t calibration_submission_sequence_ = 0;
  State state_ = State::Empty;

  friend VulkanDispatchPrepareStatus prepare_vulkan_copy_timing(
      const std::shared_ptr<VulkanRuntime> &, VulkanDeviceOperationIdentity,
      std::uint64_t, PreparedVulkanCopyTiming &, VulkanDeviceOperationDetail);
};

class PreparedVulkanDispatch {
public:
  PreparedVulkanDispatch() noexcept = default;
  PreparedVulkanDispatch(const PreparedVulkanDispatch &) = delete;
  PreparedVulkanDispatch &operator=(const PreparedVulkanDispatch &) = delete;
  PreparedVulkanDispatch(PreparedVulkanDispatch &&) noexcept;
  PreparedVulkanDispatch &operator=(PreparedVulkanDispatch &&) noexcept;
  ~PreparedVulkanDispatch();

  explicit operator bool() const noexcept;
  const VulkanRecordedDispatch &record() const noexcept;
  std::size_t timing_aggregate_slot() const noexcept {
    return aggregate_slot_;
  }
  void encode(vk::CommandBuffer command);
  // Distinguishes first encoding into a composed command from true replay.
  bool has_encoding() const noexcept;
  // Re-emits an encoded dispatch into a covering diagnostic command buffer;
  // the original prepared owner still performs submission and settlement.
  void replay(vk::CommandBuffer command) const;
  // Records a dispatch without its per-invocation query lease. When timing
  // is enabled, the recording scope supplies command-owned query storage,
  // which remains valid for later invocations of this retained body.
  void encode_retained(vk::CommandBuffer command);
  // Cached single-kernel bodies contain no invocation-specific query writes.
  // Their primary caller owns the timestamps around the execution instead.
  void encode_retained_secondary(vk::CommandBuffer secondary);
  void execute_retained_secondary(vk::CommandBuffer primary,
                                 vk::CommandBuffer secondary) const;
  // Associates a later logical operation with an already retained physical
  // dispatch without recording that dispatch again.
  void adopt_retained_encoding() noexcept;
  void defer_before_submission() noexcept;
  bool resume_deferred() noexcept;
  // Rebinds a deferred query/record to one compatible physical dispatch.
  void retarget_deferred(const VulkanKernelIdentity &kernel,
                         VulkanDispatchWorkgroups workgroups,
                         VulkanDispatchCorrelation correlation,
                         VulkanDeviceWorkload workload,
                         VulkanDeviceOperationDetail detail = {}) noexcept;
  void set_transformer_stage(VulkanTransformerStage stage) noexcept;
  void mark_submitted(
      const VulkanQueueSubmissionIdentity *queue_submission = nullptr) noexcept;
  void consume_after_completion() noexcept;
  void cancel_before_submission() noexcept;

private:
  void encode_retained_dispatch(vk::CommandBuffer command, bool timing);
  enum class State { Empty, Prepared, Encoded, Deferred, Submitted, Consumed };
  PreparedVulkanDispatch(std::shared_ptr<VulkanRuntime> runtime,
                         VulkanRecordedDispatch record,
                         std::size_t aggregate_slot) noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  std::optional<VulkanRecordedDispatch> record_;
  std::size_t aggregate_slot_ = 0;
  ExecutionDiagnosticPipelineState submission_pipeline_;
  std::uint64_t prepared_host_nanoseconds_ = 0;
  std::uint64_t submitted_host_nanoseconds_ = 0;
  std::uint64_t queue_submission_sequence_ = 0;
  std::uint64_t queue_submit_begin_host_nanoseconds_ = 0;
  std::uint64_t queue_submit_end_host_nanoseconds_ = 0;
  std::uint64_t calibration_device_tick_ = 0;
  std::uint64_t calibration_host_nanoseconds_ = 0;
  std::uint64_t calibration_max_deviation_nanoseconds_ = 0;
  std::uint64_t calibration_submission_sequence_ = 0;
  State state_ = State::Empty;

  friend class VulkanRuntime;
  friend VulkanDispatchPrepareStatus
  prepare_vulkan_dispatch(const std::shared_ptr<VulkanRuntime> &,
                          const VulkanKernelIdentity &,
                          VulkanDispatchWorkgroups, VulkanDispatchCorrelation,
                          PreparedVulkanDispatch &, VulkanDeviceWorkload,
                          VulkanDeviceOperationDetail);
  friend struct VulkanDispatchTestPeer;
  friend struct QuantizedVulkanGemmTestPeer;
};

VulkanDispatchPrepareStatus prepare_vulkan_dispatch(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanKernelIdentity &kernel, VulkanDispatchWorkgroups workgroups,
    VulkanDispatchCorrelation correlation, PreparedVulkanDispatch &result,
    VulkanDeviceWorkload workload = {},
    VulkanDeviceOperationDetail detail = {});

VulkanDispatchPrepareStatus prepare_vulkan_copy_timing(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanDeviceOperationIdentity operation, std::uint64_t command_generation,
    PreparedVulkanCopyTiming &result, VulkanDeviceOperationDetail detail = {});

} // namespace vulformer

#endif
