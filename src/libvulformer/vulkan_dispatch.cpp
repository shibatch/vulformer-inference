#include "core/source_location.hpp"
#include "execution/diagnostic_timing/device_clock_sample.hpp"
#ifdef VULFORMER_ENABLE_VULKAN

#include "vulkan_dispatch.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/vulkan_recorded_command_key.hpp"
#include "vulkan_runtime.hpp"

#include <array>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace vulformer {

std::string VulkanRecordedCommandKey::to_string() const {
  static constexpr std::array names{
      "dispatches", "pipeline", "kernel", "revision", "groups_x",
      "groups_y", "groups_z", "push_bytes", "push_word",
      "converted_input_reuse", "active_rows", "palette", "conversion",
      "conversion_root", "conversion_dependency",
      "computation_mode", "input_storage", "output_storage",
      "activation_mode", "input_bytes", "output_bytes",
      "attention_topology", "attention_push", "writer_push"};
  std::ostringstream out;
  for (const auto &[field, value] : fields_)
    out << ' ' << names.at(static_cast<std::size_t>(field)) << '=' << value;
  return out.str();
}

namespace {

thread_local VulkanRetainedKernelQueryScope *active_retained_kernel_query =
    nullptr;

[[noreturn]] void
dispatch_invariant_fault(const vulformer::SourceLocation location =
                             vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("Vulkan dispatch", location);
}

bool valid_workgroups(VulkanDispatchWorkgroups groups) noexcept {
  return groups.x != 0 && groups.y != 0 && groups.z != 0;
}

VulkanTimestampQueryIdentity
query_identity(const VulkanRecordedDispatch &record, std::size_t) noexcept {
  return {record.command_generation,
          record.dispatch_sequence,
          {VulkanDeviceOperationKind::ComputeDispatch,
           static_cast<std::uint32_t>(record.kernel.id()),
           record.kernel.revision()}};
}

VulkanTimestampQueryIdentity
query_identity(std::uint64_t command_generation,
               std::uint64_t operation_sequence,
               VulkanDeviceOperationIdentity operation) noexcept {
  return {command_generation, operation_sequence, operation};
}

// Avoids reading the host clock on the diagnostics-disabled production path.
std::uint64_t diagnostic_host_now() noexcept {
  return execution_diagnostic_timing_enabled()
             ? execution_diagnostic_now_nanoseconds()
             : 0;
}

} // namespace

VulkanRetainedKernelQueries::VulkanRetainedKernelQueries(
    std::shared_ptr<VulkanRuntime> runtime, std::uint32_t query_capacity)
    : runtime_(std::move(runtime)), capacity_(query_capacity) {
  if (!runtime_ || !capacity_ || capacity_ % 2)
    dispatch_invariant_fault();
  pool_ = runtime_->device().createQueryPoolUnique(
      vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, capacity_));
  kernels_.reserve(capacity_ / 2);
}

void VulkanRetainedKernelQueries::validate_range(
    std::size_t first, std::size_t count) const {
  if (first > kernels_.size() || count > kernels_.size() - first)
    dispatch_invariant_fault();
}

// Read only the executed interval, after the existing covering completion.
// Availability is checked without WAIT_BIT; this must never become a second
// completion wait or accumulate samples from unselected cached commands.
// O(K) values and aggregate updates for K executed kernels, outside the pool
// lane. Each update takes the aggregate owner lock; driver readback cost is
// not bounded by that operation count, although no GPU wait is requested.
void VulkanRetainedKernelQueries::accumulate_after_completion(
    std::size_t first, std::size_t count) const {
  validate_range(first, count);
  if (!count)
    return;
  std::vector<std::uint64_t> values(count * 4);
  const auto result = vkGetQueryPoolResults(
      static_cast<VkDevice>(runtime_->device()),
      static_cast<VkQueryPool>(*pool_), static_cast<std::uint32_t>(first * 2),
      static_cast<std::uint32_t>(count * 2),
      values.size() * sizeof(std::uint64_t), values.data(),
      2 * sizeof(std::uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
  if (result != VK_SUCCESS)
    dispatch_invariant_fault();
  for (std::size_t index = 0; index < count; ++index) {
    if (!values[index * 4 + 1] || !values[index * 4 + 3])
      dispatch_invariant_fault();
    const auto ticks = vulkan_elapsed_timestamp_ticks(
        values[index * 4], values[index * 4 + 2],
        runtime_->capability_snapshot().timestamp_valid_bits);
    const auto &kernel = kernels_[first + index];
    if (kernel.unowned)
      runtime_->record_diagnostic_unowned_kernel_timing(*kernel.unowned, ticks);
    else
      runtime_->record_retained_dispatch_timing(kernel.aggregate_slot, ticks);
  }
}

VulkanRetainedKernelQueryScope::VulkanRetainedKernelQueryScope(
    std::shared_ptr<VulkanRetainedKernelQueries> queries)
    : queries_(std::move(queries)), previous_(active_retained_kernel_query) {
  if (!queries_ || queries_->size() || previous_)
    dispatch_invariant_fault();
  active_retained_kernel_query = this;
}

std::unique_ptr<VulkanRetainedKernelQueryScope>
VulkanRetainedKernelQueryScope::for_recording(
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::size_t maximum_dispatches) {
  if (current() && current()->queries_->runtime_ != runtime)
    dispatch_invariant_fault();
  if (current() || !maximum_dispatches ||
      (runtime->timing_mode() == VulkanTimingMode::Disabled &&
       !execution_diagnostic_timing_enabled()) ||
      runtime->capability_snapshot().timestamp_availability !=
          VulkanTimestampAvailability::Supported)
    return {};
  if (maximum_dispatches > std::numeric_limits<std::uint32_t>::max() / 2)
    dispatch_invariant_fault();
  return std::make_unique<VulkanRetainedKernelQueryScope>(
      std::make_shared<VulkanRetainedKernelQueries>(
          runtime, static_cast<std::uint32_t>(maximum_dispatches * 2)));
}

std::unique_ptr<VulkanRetainedKernelQueryScope>
VulkanRetainedKernelQueryScope::for_primary_recording(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanCommandBufferLease &primary, std::size_t maximum_dispatches) {
  if (current() || primary.kind() != VulkanCommandBufferKind::Primary)
    dispatch_invariant_fault();
  auto scope = for_recording(runtime, maximum_dispatches);
  if (scope)
    scope->primary_ = &primary;
  else
    primary.retain_kernel_queries({}, 0, 0);
  return scope;
}

VulkanRetainedKernelQueryScope::~VulkanRetainedKernelQueryScope() {
  if (active_retained_kernel_query != this)
    dispatch_invariant_fault();
  if (primary_)
    primary_->retain_kernel_queries(queries_, 0, queries_->size());
  active_retained_kernel_query = previous_;
}

VulkanRetainedKernelQueryScope *
VulkanRetainedKernelQueryScope::current() noexcept {
  return active_retained_kernel_query;
}

std::uint32_t VulkanRetainedKernelQueryScope::begin_interval(
    vk::CommandBuffer command, VulkanRetainedKernelQueries::Kernel kernel) {
  if (!command || queries_->size() >= queries_->capacity_ / 2)
    dispatch_invariant_fault();
  const auto first = static_cast<std::uint32_t>(queries_->size() * 2);
  queries_->kernels_.push_back(kernel);
  command.resetQueryPool(*queries_->pool_, first, 2);
  command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
                         *queries_->pool_, first);
  return first;
}

void VulkanRetainedKernelQueryScope::end_interval(vk::CommandBuffer command,
                                                  std::uint32_t first) {
  command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                         *queries_->pool_, first + 1);
}

void VulkanRetainedKernelQueryScope::record(
    vk::CommandBuffer command, const VulkanRecordedDispatch &dispatch,
    std::size_t aggregate_slot, vk::CommandBuffer secondary) {
  const auto first = begin_interval(command, {aggregate_slot, {}});
  if (secondary)
    command.executeCommands(secondary);
  else
    command.dispatch(dispatch.workgroups.x, dispatch.workgroups.y,
                     dispatch.workgroups.z);
  end_interval(command, first);
}

void VulkanRetainedKernelQueryScope::execute_unowned_secondary(
    vk::CommandBuffer primary, vk::CommandBuffer secondary,
    const VulkanKernelIdentity &kernel) {
  if (!primary || !secondary)
    dispatch_invariant_fault();
  validate_vulkan_kernel_identity(kernel);
  if (auto *scope = current()) {
    const auto first = scope->begin_interval(primary, {0, kernel.id()});
    primary.executeCommands(secondary);
    scope->end_interval(primary, first);
  } else {
    primary.executeCommands(secondary);
  }
}

PreparedVulkanCopyTiming::PreparedVulkanCopyTiming(
    std::shared_ptr<VulkanRuntime> runtime,
    VulkanDeviceOperationIdentity operation, std::uint64_t command_generation,
    std::uint64_t operation_sequence, std::optional<std::size_t> query_slot,
    std::uint64_t query_generation, VulkanDeviceOperationDetail detail) noexcept
    : runtime_(std::move(runtime)), operation_(operation),
      command_generation_(command_generation),
      operation_sequence_(operation_sequence), query_slot_(query_slot),
      query_generation_(query_generation), detail_(detail),
      prepared_host_nanoseconds_(diagnostic_host_now()),
      state_(State::Prepared) {}

PreparedVulkanCopyTiming::PreparedVulkanCopyTiming(
    PreparedVulkanCopyTiming &&other) noexcept
    : runtime_(std::move(other.runtime_)), operation_(other.operation_),
      command_generation_(other.command_generation_),
      operation_sequence_(other.operation_sequence_),
      query_slot_(other.query_slot_),
      query_generation_(other.query_generation_), detail_(other.detail_),
      submission_pipeline_(other.submission_pipeline_),
      prepared_host_nanoseconds_(other.prepared_host_nanoseconds_),
      submitted_host_nanoseconds_(other.submitted_host_nanoseconds_),
      queue_submission_sequence_(other.queue_submission_sequence_),
      queue_submit_begin_host_nanoseconds_(
          other.queue_submit_begin_host_nanoseconds_),
      queue_submit_end_host_nanoseconds_(
          other.queue_submit_end_host_nanoseconds_),
      calibration_device_tick_(other.calibration_device_tick_),
      calibration_host_nanoseconds_(other.calibration_host_nanoseconds_),
      calibration_max_deviation_nanoseconds_(
          other.calibration_max_deviation_nanoseconds_),
      calibration_submission_sequence_(other.calibration_submission_sequence_),
      state_(other.state_) {
  other.query_slot_.reset();
  other.state_ = State::Empty;
}

PreparedVulkanCopyTiming &
PreparedVulkanCopyTiming::operator=(PreparedVulkanCopyTiming &&other) noexcept {
  if (this == &other)
    return *this;
  if (state_ != State::Empty && state_ != State::Consumed)
    dispatch_invariant_fault();
  runtime_ = std::move(other.runtime_);
  operation_ = other.operation_;
  command_generation_ = other.command_generation_;
  operation_sequence_ = other.operation_sequence_;
  query_slot_ = other.query_slot_;
  query_generation_ = other.query_generation_;
  detail_ = other.detail_;
  submission_pipeline_ = other.submission_pipeline_;
  prepared_host_nanoseconds_ = other.prepared_host_nanoseconds_;
  submitted_host_nanoseconds_ = other.submitted_host_nanoseconds_;
  queue_submission_sequence_ = other.queue_submission_sequence_;
  queue_submit_begin_host_nanoseconds_ =
      other.queue_submit_begin_host_nanoseconds_;
  queue_submit_end_host_nanoseconds_ = other.queue_submit_end_host_nanoseconds_;
  calibration_device_tick_ = other.calibration_device_tick_;
  calibration_host_nanoseconds_ = other.calibration_host_nanoseconds_;
  calibration_max_deviation_nanoseconds_ =
      other.calibration_max_deviation_nanoseconds_;
  calibration_submission_sequence_ = other.calibration_submission_sequence_;
  state_ = other.state_;
  other.query_slot_.reset();
  other.state_ = State::Empty;
  return *this;
}

PreparedVulkanCopyTiming::~PreparedVulkanCopyTiming() {
  if (state_ == State::Prepared || state_ == State::Begun ||
      state_ == State::Encoded) {
    cancel_before_submission();
    return;
  }
  if (state_ != State::Empty && state_ != State::Consumed)
    dispatch_invariant_fault();
}

PreparedVulkanCopyTiming::operator bool() const noexcept {
  return runtime_ && state_ != State::Empty && state_ != State::Consumed;
}

void PreparedVulkanCopyTiming::encode_begin(vk::CommandBuffer command) {
  if (!*this || state_ != State::Prepared || !command)
    dispatch_invariant_fault();
  if (query_slot_) {
    const auto first =
        static_cast<std::uint32_t>(*query_slot_ * std::size_t{2});
    command.resetQueryPool(runtime_->timestamp_query_pool(), first, 2);
    command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
                           runtime_->timestamp_query_pool(), first);
  }
  state_ = State::Begun;
}

void PreparedVulkanCopyTiming::encode_end(vk::CommandBuffer command) {
  if (!*this || state_ != State::Begun || !command)
    dispatch_invariant_fault();
  if (query_slot_) {
    const auto first =
        static_cast<std::uint32_t>(*query_slot_ * std::size_t{2});
    command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                           runtime_->timestamp_query_pool(), first + 1);
  }
  state_ = State::Encoded;
}

void PreparedVulkanCopyTiming::replay_begin(vk::CommandBuffer command) const {
  if (!*this || state_ != State::Encoded || !command)
    dispatch_invariant_fault();
  if (query_slot_) {
    const auto first =
        static_cast<std::uint32_t>(*query_slot_ * std::size_t{2});
    command.resetQueryPool(runtime_->timestamp_query_pool(), first, 2);
    command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
                           runtime_->timestamp_query_pool(), first);
  }
}

void PreparedVulkanCopyTiming::replay_end(vk::CommandBuffer command) const {
  if (!*this || state_ != State::Encoded || !command)
    dispatch_invariant_fault();
  if (query_slot_) {
    const auto first =
        static_cast<std::uint32_t>(*query_slot_ * std::size_t{2});
    command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                           runtime_->timestamp_query_pool(), first + 1);
  }
}

void PreparedVulkanCopyTiming::adopt_retained_encoding() noexcept {
  if (!*this || (state_ != State::Prepared && state_ != State::Encoded))
    dispatch_invariant_fault();
  if (query_slot_) {
    runtime_->release_timestamp_query(
        *query_slot_, query_generation_,
        query_identity(command_generation_, operation_sequence_, operation_));
    query_slot_.reset();
    query_generation_ = 0;
  }
  state_ = State::Encoded;
}

void PreparedVulkanCopyTiming::mark_submitted(
    const VulkanQueueSubmissionIdentity *queue_submission) noexcept {
  if (!*this || state_ != State::Encoded)
    dispatch_invariant_fault();
  record_execution_diagnostic_device_submission(runtime_->runtime_identity(),
                                                operation_);
  submission_pipeline_ = current_execution_diagnostic_pipeline_state();
  submitted_host_nanoseconds_ = diagnostic_host_now();
  if (queue_submission) {
    queue_submission_sequence_ = queue_submission->diagnostic_sequence();
    queue_submit_begin_host_nanoseconds_ =
        queue_submission->diagnostic_submit_begin_host_nanoseconds();
    queue_submit_end_host_nanoseconds_ =
        queue_submission->diagnostic_submit_end_host_nanoseconds();
    const auto &calibration = queue_submission->diagnostic_clock_calibration();
    calibration_device_tick_ = calibration.device_tick;
    calibration_host_nanoseconds_ = calibration.host_monotonic_nanoseconds;
    calibration_max_deviation_nanoseconds_ =
        calibration.max_deviation_nanoseconds;
    calibration_submission_sequence_ = calibration.submission_sequence;
    if (execution_diagnostic_timing_enabled() &&
        (!queue_submission_sequence_ || !queue_submit_begin_host_nanoseconds_ ||
         !queue_submit_end_host_nanoseconds_ ||
         queue_submit_end_host_nanoseconds_ <
             queue_submit_begin_host_nanoseconds_))
      dispatch_invariant_fault();
    if (queue_submit_end_host_nanoseconds_)
      submitted_host_nanoseconds_ = queue_submit_end_host_nanoseconds_;
  }
  state_ = State::Submitted;
}

void PreparedVulkanCopyTiming::defer_before_submission() noexcept {
  if (!*this || state_ != State::Prepared)
    dispatch_invariant_fault();
  if (query_slot_) {
    runtime_->defer_timestamp_query(
        *query_slot_, query_generation_,
        query_identity(command_generation_, operation_sequence_, operation_));
    query_slot_.reset();
    query_generation_ = 0;
  }
  state_ = State::Deferred;
}

bool PreparedVulkanCopyTiming::resume_deferred() noexcept {
  if (!*this || state_ != State::Deferred)
    dispatch_invariant_fault();
  const bool timed =
      runtime_->timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      runtime_->capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported;
  if (timed) {
    std::size_t slot = 0;
    std::uint64_t generation = 0;
    if (!runtime_->claim_deferred_timestamp_query(
            slot, generation,
            query_identity(command_generation_, operation_sequence_,
                           operation_)))
      return false;
    query_slot_ = slot;
    query_generation_ = generation;
  }
  state_ = State::Prepared;
  return true;
}

void PreparedVulkanCopyTiming::retarget_deferred(
    VulkanDeviceOperationIdentity operation,
    VulkanDeviceOperationDetail detail) noexcept {
  if (!*this || state_ != State::Deferred ||
      operation.kind == VulkanDeviceOperationKind::ComputeDispatch ||
      !operation.stable_id || operation.revision != 1)
    dispatch_invariant_fault();
  operation_ = operation;
  detail_ = detail;
  prepared_host_nanoseconds_ = diagnostic_host_now();
}

void PreparedVulkanCopyTiming::set_transformer_stage(
    VulkanTransformerStage stage) noexcept {
  if (!*this || state_ == State::Submitted || state_ == State::Consumed ||
      stage == VulkanTransformerStage::Unattributed)
    dispatch_invariant_fault();
  detail_.transformer_stage = stage;
}

void PreparedVulkanCopyTiming::consume_after_completion() noexcept {
  if (!*this || state_ != State::Submitted)
    dispatch_invariant_fault();
  if (query_slot_) {
    const auto first =
        static_cast<std::uint32_t>(*query_slot_ * std::size_t{2});
    std::array<std::uint64_t, 4> values{};
    const auto result = vkGetQueryPoolResults(
        static_cast<VkDevice>(runtime_->device()),
        static_cast<VkQueryPool>(runtime_->timestamp_query_pool()), first, 2,
        sizeof(values), values.data(), 2 * sizeof(std::uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS || values[1] == 0 || values[3] == 0)
      dispatch_invariant_fault();
    const auto ticks = vulkan_elapsed_timestamp_ticks(
        values[0], values[2],
        runtime_->capability_snapshot_.timestamp_valid_bits);
    const auto period = runtime_->capability_snapshot_.timestamp_period;
    const auto mask = vulkan_timestamp_mask(
        runtime_->capability_snapshot_.timestamp_valid_bits);
    if (usable_device_clock_sample(0, ticks, mask, period))
      record_execution_diagnostic_timing(
          ExecutionDiagnosticStage::VulkanDeviceTransfer,
          static_cast<std::uint64_t>(static_cast<long double>(ticks) * period));
    record_execution_diagnostic_device_interval(
        {runtime_->runtime_identity(),
         operation_,
         {},
         operation_sequence_,
         values[0],
         ticks,
         vulkan_timestamp_mask(
             runtime_->capability_snapshot_.timestamp_valid_bits),
         runtime_->capability_snapshot_.timestamp_period,
         submission_pipeline_,
         current_execution_diagnostic_pipeline_state(),
         detail_,
         prepared_host_nanoseconds_,
         submitted_host_nanoseconds_,
         diagnostic_host_now(),
         queue_submission_sequence_,
         queue_submit_begin_host_nanoseconds_,
         queue_submit_end_host_nanoseconds_,
         calibration_device_tick_,
         calibration_host_nanoseconds_,
         calibration_max_deviation_nanoseconds_,
         calibration_submission_sequence_});
    runtime_->release_timestamp_query(
        *query_slot_, query_generation_,
        query_identity(command_generation_, operation_sequence_, operation_));
  }
  state_ = State::Consumed;
  runtime_.reset();
}

void PreparedVulkanCopyTiming::cancel_before_submission() noexcept {
  if (!*this || (state_ != State::Prepared && state_ != State::Begun &&
                 state_ != State::Encoded && state_ != State::Deferred))
    dispatch_invariant_fault();
  if (state_ == State::Deferred &&
      runtime_->timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      runtime_->capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported)
    runtime_->release_deferred_timestamp_query();
  else if (query_slot_)
    runtime_->release_timestamp_query(
        *query_slot_, query_generation_,
        query_identity(command_generation_, operation_sequence_, operation_));
  state_ = State::Consumed;
  runtime_.reset();
}

VulkanDispatchPrepareStatus prepare_vulkan_copy_timing(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanDeviceOperationIdentity operation, std::uint64_t command_generation,
    PreparedVulkanCopyTiming &result, VulkanDeviceOperationDetail detail) {
  if (!runtime || result || command_generation == 0 ||
      operation.kind == VulkanDeviceOperationKind::ComputeDispatch ||
      !operation.stable_id || operation.revision != 1)
    throw std::invalid_argument("invalid Vulkan copy timing preparation");
  const bool timed =
      runtime->timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      runtime->capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported;
  if (!timed)
    return VulkanDispatchPrepareStatus::Prepared;
  const auto sequence = runtime->take_device_operation_sequence();
  std::uint64_t query_generation = 0;
  std::size_t query_slot = 0;
  if (!runtime->try_reserve_timestamp_query(
          query_slot, query_generation,
          query_identity(command_generation, sequence, operation)))
    return VulkanDispatchPrepareStatus::QueryBackpressured;
  result =
      PreparedVulkanCopyTiming(runtime, operation, command_generation, sequence,
                               query_slot, query_generation, detail);
  return VulkanDispatchPrepareStatus::Prepared;
}

PreparedVulkanDispatch::PreparedVulkanDispatch(
    std::shared_ptr<VulkanRuntime> runtime, VulkanRecordedDispatch record,
    std::size_t aggregate_slot) noexcept
    : runtime_(std::move(runtime)), record_(std::move(record)),
      aggregate_slot_(aggregate_slot),
      prepared_host_nanoseconds_(diagnostic_host_now()),
      state_(State::Prepared) {}

PreparedVulkanDispatch::PreparedVulkanDispatch(
    PreparedVulkanDispatch &&other) noexcept
    : runtime_(std::move(other.runtime_)), record_(std::move(other.record_)),
      aggregate_slot_(other.aggregate_slot_),
      submission_pipeline_(other.submission_pipeline_),
      prepared_host_nanoseconds_(other.prepared_host_nanoseconds_),
      submitted_host_nanoseconds_(other.submitted_host_nanoseconds_),
      queue_submission_sequence_(other.queue_submission_sequence_),
      queue_submit_begin_host_nanoseconds_(
          other.queue_submit_begin_host_nanoseconds_),
      queue_submit_end_host_nanoseconds_(
          other.queue_submit_end_host_nanoseconds_),
      calibration_device_tick_(other.calibration_device_tick_),
      calibration_host_nanoseconds_(other.calibration_host_nanoseconds_),
      calibration_max_deviation_nanoseconds_(
          other.calibration_max_deviation_nanoseconds_),
      calibration_submission_sequence_(other.calibration_submission_sequence_),
      state_(other.state_) {
  other.record_.reset();
  other.state_ = State::Empty;
}

PreparedVulkanDispatch &
PreparedVulkanDispatch::operator=(PreparedVulkanDispatch &&other) noexcept {
  if (this == &other)
    return *this;
  if (state_ != State::Empty && state_ != State::Consumed)
    dispatch_invariant_fault();
  runtime_ = std::move(other.runtime_);
  record_ = std::move(other.record_);
  aggregate_slot_ = other.aggregate_slot_;
  submission_pipeline_ = other.submission_pipeline_;
  prepared_host_nanoseconds_ = other.prepared_host_nanoseconds_;
  submitted_host_nanoseconds_ = other.submitted_host_nanoseconds_;
  queue_submission_sequence_ = other.queue_submission_sequence_;
  queue_submit_begin_host_nanoseconds_ =
      other.queue_submit_begin_host_nanoseconds_;
  queue_submit_end_host_nanoseconds_ = other.queue_submit_end_host_nanoseconds_;
  calibration_device_tick_ = other.calibration_device_tick_;
  calibration_host_nanoseconds_ = other.calibration_host_nanoseconds_;
  calibration_max_deviation_nanoseconds_ =
      other.calibration_max_deviation_nanoseconds_;
  calibration_submission_sequence_ = other.calibration_submission_sequence_;
  state_ = other.state_;
  other.record_.reset();
  other.state_ = State::Empty;
  return *this;
}

PreparedVulkanDispatch::~PreparedVulkanDispatch() {
  // An unsubmitted record is a preparation resource, even when its enclosing
  // operation has not yet been constructed. Submitted records still require
  // their exact completion owner and cannot be reclaimed by unwinding.
  if (state_ == State::Prepared || state_ == State::Encoded ||
      state_ == State::Deferred) {
    cancel_before_submission();
    return;
  }
  if (state_ != State::Empty && state_ != State::Consumed)
    dispatch_invariant_fault();
}

PreparedVulkanDispatch::operator bool() const noexcept {
  return runtime_ && record_ && state_ != State::Empty &&
         state_ != State::Consumed;
}

const VulkanRecordedDispatch &PreparedVulkanDispatch::record() const noexcept {
  if (!*this)
    dispatch_invariant_fault();
  return *record_;
}

void PreparedVulkanDispatch::encode(vk::CommandBuffer command) {
  if (state_ != State::Prepared || !record_ || !command)
    dispatch_invariant_fault();
  validate_vulkan_kernel_identity(record_->kernel);
  if (record_->timestamp_query_slot) {
    const auto first = static_cast<std::uint32_t>(
        *record_->timestamp_query_slot * std::size_t{2});
    command.resetQueryPool(runtime_->timestamp_query_pool(), first, 2);
    command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
                           runtime_->timestamp_query_pool(), first);
    command.dispatch(record_->workgroups.x, record_->workgroups.y,
                     record_->workgroups.z);
    command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                           runtime_->timestamp_query_pool(), first + 1);
  } else {
    command.dispatch(record_->workgroups.x, record_->workgroups.y,
                     record_->workgroups.z);
  }
  state_ = State::Encoded;
  runtime_->instrumentation().encoded_compute_dispatch_count.fetch_add(
      1, std::memory_order_relaxed);
}

bool PreparedVulkanDispatch::has_encoding() const noexcept {
  return state_ == State::Encoded;
}

void PreparedVulkanDispatch::replay(vk::CommandBuffer command) const {
  if (state_ != State::Encoded || !record_ || !command)
    dispatch_invariant_fault();
  validate_vulkan_kernel_identity(record_->kernel);
  if (record_->timestamp_query_slot) {
    const auto first = static_cast<std::uint32_t>(
        *record_->timestamp_query_slot * std::size_t{2});
    command.resetQueryPool(runtime_->timestamp_query_pool(), first, 2);
    command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
                           runtime_->timestamp_query_pool(), first);
    command.dispatch(record_->workgroups.x, record_->workgroups.y,
                     record_->workgroups.z);
    command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
                           runtime_->timestamp_query_pool(), first + 1);
  } else {
    command.dispatch(record_->workgroups.x, record_->workgroups.y,
                     record_->workgroups.z);
  }
  runtime_->instrumentation().encoded_compute_dispatch_count.fetch_add(
      1, std::memory_order_relaxed);
}

void PreparedVulkanDispatch::encode_retained(vk::CommandBuffer command) {
  encode_retained_dispatch(command, true);
}

void PreparedVulkanDispatch::encode_retained_secondary(
    vk::CommandBuffer secondary) {
  encode_retained_dispatch(secondary, false);
}

void PreparedVulkanDispatch::execute_retained_secondary(
    vk::CommandBuffer primary, vk::CommandBuffer secondary) const {
  if (state_ != State::Encoded || !record_ || !primary || !secondary)
    dispatch_invariant_fault();
  if (auto *query = VulkanRetainedKernelQueryScope::current())
    query->record(primary, *record_, aggregate_slot_, secondary);
  else
    primary.executeCommands(secondary);
}

void PreparedVulkanDispatch::encode_retained_dispatch(vk::CommandBuffer command,
                                                     bool timing) {
  if ((state_ != State::Prepared && state_ != State::Encoded) || !record_ ||
      !command)
    dispatch_invariant_fault();
  validate_vulkan_kernel_identity(record_->kernel);
  if (record_->timestamp_query_slot) {
    runtime_->release_timestamp_query(
        *record_->timestamp_query_slot, record_->timestamp_query_generation,
        query_identity(*record_, aggregate_slot_));
    record_->timestamp_query_slot.reset();
    record_->timestamp_query_generation = 0;
  }
  auto *query = timing ? VulkanRetainedKernelQueryScope::current() : nullptr;
  if (query)
    query->record(command, *record_, aggregate_slot_);
  else
    command.dispatch(record_->workgroups.x, record_->workgroups.y,
                     record_->workgroups.z);
  state_ = State::Encoded;
  runtime_->instrumentation().encoded_compute_dispatch_count.fetch_add(
      1, std::memory_order_relaxed);
}

void PreparedVulkanDispatch::adopt_retained_encoding() noexcept {
  if ((state_ != State::Prepared && state_ != State::Encoded) || !record_)
    dispatch_invariant_fault();
  if (record_->timestamp_query_slot) {
    runtime_->release_timestamp_query(
        *record_->timestamp_query_slot, record_->timestamp_query_generation,
        query_identity(*record_, aggregate_slot_));
    record_->timestamp_query_slot.reset();
    record_->timestamp_query_generation = 0;
  }
  state_ = State::Encoded;
}

void PreparedVulkanDispatch::mark_submitted(
    const VulkanQueueSubmissionIdentity *queue_submission) noexcept {
  if (state_ != State::Encoded || !record_)
    dispatch_invariant_fault();
  try {
    validate_vulkan_kernel_identity(record_->kernel);
  } catch (...) {
    dispatch_invariant_fault();
  }
  runtime_->validate_dispatch_aggregate(aggregate_slot_, record_->kernel);
  runtime_->record_dispatch_submission(
      aggregate_slot_, record_->timestamp_query_slot.has_value());
  record_execution_diagnostic_device_submission(
      record_->runtime_identity,
      {VulkanDeviceOperationKind::ComputeDispatch,
       static_cast<std::uint32_t>(record_->kernel.id()),
       record_->kernel.revision()},
      record_->workload);
  submission_pipeline_ = current_execution_diagnostic_pipeline_state();
  submitted_host_nanoseconds_ = diagnostic_host_now();
  if (queue_submission) {
    queue_submission_sequence_ = queue_submission->diagnostic_sequence();
    queue_submit_begin_host_nanoseconds_ =
        queue_submission->diagnostic_submit_begin_host_nanoseconds();
    queue_submit_end_host_nanoseconds_ =
        queue_submission->diagnostic_submit_end_host_nanoseconds();
    const auto &calibration = queue_submission->diagnostic_clock_calibration();
    calibration_device_tick_ = calibration.device_tick;
    calibration_host_nanoseconds_ = calibration.host_monotonic_nanoseconds;
    calibration_max_deviation_nanoseconds_ =
        calibration.max_deviation_nanoseconds;
    calibration_submission_sequence_ = calibration.submission_sequence;
    if (execution_diagnostic_timing_enabled() &&
        (!queue_submission_sequence_ || !queue_submit_begin_host_nanoseconds_ ||
         !queue_submit_end_host_nanoseconds_ ||
         queue_submit_end_host_nanoseconds_ <
             queue_submit_begin_host_nanoseconds_))
      dispatch_invariant_fault();
    if (queue_submit_end_host_nanoseconds_)
      submitted_host_nanoseconds_ = queue_submit_end_host_nanoseconds_;
  }
  state_ = State::Submitted;
}

void PreparedVulkanDispatch::defer_before_submission() noexcept {
  // Logical members may relinquish their query before any physical encoding.
  if ((state_ != State::Prepared && state_ != State::Encoded) || !record_)
    dispatch_invariant_fault();
  if (record_->timestamp_query_slot) {
    runtime_->defer_timestamp_query(*record_->timestamp_query_slot,
                                    record_->timestamp_query_generation,
                                    query_identity(*record_, aggregate_slot_));
    record_->timestamp_query_slot.reset();
    record_->timestamp_query_generation = 0;
  }
  state_ = State::Deferred;
}

bool PreparedVulkanDispatch::resume_deferred() noexcept {
  if (state_ != State::Deferred || !record_)
    dispatch_invariant_fault();
  const bool timed =
      runtime_->timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      runtime_->capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported;
  if (timed) {
    std::size_t slot = 0;
    std::uint64_t generation = 0;
    if (!runtime_->claim_deferred_timestamp_query(
            slot, generation, query_identity(*record_, aggregate_slot_)))
      return false;
    record_->timestamp_query_slot = slot;
    record_->timestamp_query_generation = generation;
  }
  state_ = State::Prepared;
  return true;
}

void PreparedVulkanDispatch::retarget_deferred(
    const VulkanKernelIdentity &kernel, VulkanDispatchWorkgroups workgroups,
    VulkanDispatchCorrelation correlation, VulkanDeviceWorkload workload,
    VulkanDeviceOperationDetail detail) noexcept {
  if (state_ != State::Deferred || !record_ || workgroups.x == 0 ||
      workgroups.y == 0 || workgroups.z == 0 ||
      correlation.command_generation != record_->command_generation ||
      correlation.logical_range_end < correlation.logical_range_begin)
    dispatch_invariant_fault();
  try {
    validate_vulkan_kernel_identity(kernel);
  } catch (...) {
    dispatch_invariant_fault();
  }
  const auto &capability = runtime_->capability_snapshot_;
  if (workgroups.x > capability.max_workgroup_count_x ||
      workgroups.y > capability.max_workgroup_count_y ||
      workgroups.z > capability.max_workgroup_count_z)
    dispatch_invariant_fault();
  // Retargeting may cross a kernel specialization boundary.  Bind that
  // kernel's fixed timing slot before the deferred dispatch becomes visible.
  try {
    aggregate_slot_ = runtime_->prepare_timing_aggregate(kernel);
  } catch (...) {
    dispatch_invariant_fault();
  }
  if (aggregate_slot_ != static_cast<std::size_t>(kernel.id()) - 1)
    dispatch_invariant_fault();
  record_->kernel = kernel;
  record_->correlation = correlation;
  record_->workgroups = workgroups;
  record_->workload = workload;
  if (detail.workload == VulkanDeviceWorkload{})
    detail.workload = workload;
  record_->detail = detail;
  prepared_host_nanoseconds_ = diagnostic_host_now();
}

void PreparedVulkanDispatch::set_transformer_stage(
    VulkanTransformerStage stage) noexcept {
  if (!*this || state_ == State::Submitted || state_ == State::Consumed ||
      !record_ || stage == VulkanTransformerStage::Unattributed)
    dispatch_invariant_fault();
  record_->detail.transformer_stage = stage;
}

void PreparedVulkanDispatch::consume_after_completion() noexcept {
  if (state_ != State::Submitted || !record_)
    dispatch_invariant_fault();
  try {
    validate_vulkan_kernel_identity(record_->kernel);
  } catch (...) {
    dispatch_invariant_fault();
  }
  runtime_->validate_dispatch_aggregate(aggregate_slot_, record_->kernel);
  if (record_->timestamp_query_slot) {
    const auto first = static_cast<std::uint32_t>(
        *record_->timestamp_query_slot * std::size_t{2});
    std::array<std::uint64_t, 4> values{};
    const auto result = vkGetQueryPoolResults(
        static_cast<VkDevice>(runtime_->device()),
        static_cast<VkQueryPool>(runtime_->timestamp_query_pool()), first, 2,
        sizeof(values), values.data(), 2 * sizeof(std::uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS || values[1] == 0 || values[3] == 0)
      dispatch_invariant_fault();
    const auto ticks = vulkan_elapsed_timestamp_ticks(
        values[0], values[2],
        runtime_->capability_snapshot_.timestamp_valid_bits);
    runtime_->record_dispatch_timing(aggregate_slot_, ticks);
    record_execution_diagnostic_device_interval(
        {record_->runtime_identity,
         {VulkanDeviceOperationKind::ComputeDispatch,
          static_cast<std::uint32_t>(record_->kernel.id()),
          record_->kernel.revision()},
         record_->workload,
         record_->dispatch_sequence,
         values[0],
         ticks,
         vulkan_timestamp_mask(
             runtime_->capability_snapshot_.timestamp_valid_bits),
         runtime_->capability_snapshot_.timestamp_period,
         submission_pipeline_,
         current_execution_diagnostic_pipeline_state(),
         record_->detail,
         prepared_host_nanoseconds_,
         submitted_host_nanoseconds_,
         diagnostic_host_now(),
         queue_submission_sequence_,
         queue_submit_begin_host_nanoseconds_,
         queue_submit_end_host_nanoseconds_,
         calibration_device_tick_,
         calibration_host_nanoseconds_,
         calibration_max_deviation_nanoseconds_,
         calibration_submission_sequence_});
    runtime_->release_timestamp_query(
        *record_->timestamp_query_slot, record_->timestamp_query_generation,
        query_identity(*record_, aggregate_slot_));
  }
  state_ = State::Consumed;
  record_.reset();
  runtime_.reset();
}

void PreparedVulkanDispatch::cancel_before_submission() noexcept {
  if ((state_ != State::Prepared && state_ != State::Encoded &&
       state_ != State::Deferred) ||
      !record_)
    dispatch_invariant_fault();
  if (state_ == State::Deferred &&
      runtime_->timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      runtime_->capability_snapshot_.timestamp_availability ==
          VulkanTimestampAvailability::Supported)
    runtime_->release_deferred_timestamp_query();
  else if (record_->timestamp_query_slot)
    runtime_->release_timestamp_query(
        *record_->timestamp_query_slot, record_->timestamp_query_generation,
        query_identity(*record_, aggregate_slot_));
  state_ = State::Consumed;
  record_.reset();
  runtime_.reset();
}

VulkanDispatchPrepareStatus prepare_vulkan_dispatch(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanKernelIdentity &kernel, VulkanDispatchWorkgroups workgroups,
    VulkanDispatchCorrelation correlation, PreparedVulkanDispatch &result,
    VulkanDeviceWorkload workload, VulkanDeviceOperationDetail detail) {
  if (!runtime || result || !valid_workgroups(workgroups) ||
      correlation.command_generation == 0 ||
      correlation.logical_range_end < correlation.logical_range_begin)
    throw std::invalid_argument("invalid Vulkan dispatch preparation");
  validate_vulkan_kernel_identity(kernel);
  const auto &capability = runtime->capability_snapshot_;
  if (workgroups.x > capability.max_workgroup_count_x ||
      workgroups.y > capability.max_workgroup_count_y ||
      workgroups.z > capability.max_workgroup_count_z)
    throw std::invalid_argument("Vulkan dispatch workgroups exceed device");

  if (detail.workload == VulkanDeviceWorkload{})
    detail.workload = workload;

  const auto aggregate_slot = static_cast<std::size_t>(kernel.id()) - 1;
  const auto sequence = runtime->take_device_operation_sequence();
  std::optional<std::size_t> query_slot;
  std::uint64_t query_generation = 0;
  const bool timed =
      runtime->timing_mode_ == VulkanTimingMode::EnabledIfSupported &&
      capability.timestamp_availability ==
          VulkanTimestampAvailability::Supported;
  if (timed) {
    std::size_t reserved_slot = 0;
    if (!runtime->try_reserve_timestamp_query(
            reserved_slot, query_generation,
            {correlation.command_generation,
             sequence,
             {VulkanDeviceOperationKind::ComputeDispatch,
              static_cast<std::uint32_t>(kernel.id()), kernel.revision()}}))
      return VulkanDispatchPrepareStatus::QueryBackpressured;
    query_slot = reserved_slot;
  }

  try {
    if (runtime->prepare_timing_aggregate(kernel) != aggregate_slot)
      dispatch_invariant_fault();
  } catch (...) {
    if (query_slot)
      runtime->release_timestamp_query(
          *query_slot, query_generation,
          {correlation.command_generation,
           sequence,
           {VulkanDeviceOperationKind::ComputeDispatch,
            static_cast<std::uint32_t>(kernel.id()), kernel.revision()}});
    throw;
  }

  VulkanRecordedDispatch record{kernel,          runtime->runtime_identity_,
                                runtime->place_, correlation.command_generation,
                                sequence,        correlation,
                                workgroups,      workload,
                                detail,          query_slot,
                                query_generation};
  result = PreparedVulkanDispatch(runtime, std::move(record), aggregate_slot);
  return VulkanDispatchPrepareStatus::Prepared;
}

} // namespace vulformer

#endif
