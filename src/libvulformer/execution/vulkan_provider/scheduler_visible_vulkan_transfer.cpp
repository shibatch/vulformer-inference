#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/scheduler_visible_vulkan_transfer.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

[[noreturn]] void admitted_fault(
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("scheduler-visible Vulkan transfer", location);
}

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}

bool same_owner(const std::shared_ptr<VulkanRuntime> &left,
                const std::shared_ptr<VulkanRuntime> &right) noexcept {
  return left && right && !left.owner_before(right) &&
         !right.owner_before(left);
}

template <class Left, class Right>
bool same_shared_owner(const std::shared_ptr<Left> &left,
                       const std::shared_ptr<Right> &right) noexcept {
  return left && right && !left.owner_before(right) &&
         !right.owner_before(left);
}

PhysicalMemoryKind compute_memory_kind(TensorMemoryKind kind) {
  switch (kind) {
  case TensorMemoryKind::GpuDeviceLocal:
    return PhysicalMemoryKind::DeviceLocal;
  case TensorMemoryKind::GpuHostVisible:
    return PhysicalMemoryKind::DeviceHostVisible;
  case TensorMemoryKind::GpuStaging:
    return PhysicalMemoryKind::DeviceStaging;
  default:
    throw std::invalid_argument("scheduler compute storage is not Vulkan");
  }
}

void validate_compute_storage(const PhysicalStorageRange &range,
                              const std::shared_ptr<TensorStorage> &storage,
                              const std::shared_ptr<VulkanRuntime> &runtime,
                              const char *message) {
  if (!storage || !runtime || !storage->is_vulkan_storage() ||
      !same_shared_owner(range.owner, storage) ||
      range.owner.get() != storage.get() ||
      range.storage_identity != storage->storage_identity() ||
      range.kind != PhysicalStorageKind::Device ||
      range.place != storage->place() ||
      range.memory_kind != compute_memory_kind(storage->memory_kind()) ||
      range.offset_bytes > storage->capacity_bytes() ||
      range.size_bytes > storage->capacity_bytes() - range.offset_bytes ||
      storage->vulkan_buffer().runtime() != runtime ||
      storage->vulkan_buffer().place() != range.place)
    throw std::invalid_argument(message);
}

PhysicalGemmCompletion
completion_identity(const PhysicalGemmOperation &operation) noexcept {
  return {operation.request, operation.job, operation.unit, operation.operation,
          operation.request_epoch};
}

bool same_completion(const PhysicalGemmCompletion &left,
                     const PhysicalGemmCompletion &right) noexcept {
  return left.request == right.request && left.job == right.job &&
         left.unit == right.unit && left.operation == right.operation &&
         left.request_epoch == right.request_epoch;
}

} // namespace

struct PreparedSchedulerVulkanTransferChain::State {
  enum class TransferState { Pending, Ready, Claimed, Completed, Settled };

  struct Transfer {
    SchedulerVulkanTransferIdentity identity;
    PhysicalBridgeTransfer bridge;
    std::shared_ptr<TensorStorage> source_storage;
    std::shared_ptr<TensorStorage> destination_storage;
    std::shared_ptr<VulkanRuntime> runtime;
    std::optional<PreparedVulkanTransfer> prepared;
    PreparedVulkanTransferCancellation cancellation;
    TransferState state = TransferState::Pending;
  };

  PhysicalGemmOperation operation;
  std::optional<Transfer> input;
  std::optional<Transfer> output;
  std::shared_ptr<VulkanRuntime> runtime;
  std::optional<SchedulerVulkanComputeBinding> compute;
  std::size_t transfer_count = 0;
  std::size_t retained_bytes = 0;
  bool compute_ready = false;
  std::uint64_t compute_ready_sequence = 0;
  bool compute_claimed = false;
  bool compute_completed = false;
  bool cancelled = false;
};

struct SchedulerVisibleVulkanTransferAuthority::Slot {
  std::unique_ptr<PreparedSchedulerVulkanTransferChain::State> state;
  std::uint64_t generation = 0;
};

struct SchedulerVisibleVulkanTransferAuthority::ReadyEntry {
  std::size_t slot = 0;
  std::uint64_t generation = 0;
  bool output = false;
  bool valid = false;
};

struct SchedulerVisibleVulkanTransferAuthority::MailboxEntry {
  std::optional<SchedulerVulkanTransferExecutionCompletion> completion;
};

struct SchedulerVisibleVulkanTransferAuthority::Delivery {
  std::shared_ptr<PhysicalGemmCompletionRoute> route;
  PhysicalGemmCompletion completion;
};

PreparedSchedulerVulkanTransferChain::
    PreparedSchedulerVulkanTransferChain() noexcept = default;
PreparedSchedulerVulkanTransferChain::PreparedSchedulerVulkanTransferChain(
    std::unique_ptr<State> state) noexcept
    : state_(std::move(state)) {}
PreparedSchedulerVulkanTransferChain::PreparedSchedulerVulkanTransferChain(
    PreparedSchedulerVulkanTransferChain &&) noexcept = default;
PreparedSchedulerVulkanTransferChain &
PreparedSchedulerVulkanTransferChain::operator=(
    PreparedSchedulerVulkanTransferChain &&) noexcept = default;
PreparedSchedulerVulkanTransferChain::~PreparedSchedulerVulkanTransferChain() =
    default;
PreparedSchedulerVulkanTransferChain::operator bool() const noexcept {
  return static_cast<bool>(state_);
}

SchedulerVulkanTransferClaim::SchedulerVulkanTransferClaim(
    SchedulerVulkanTransferIdentity identity, std::size_t slot,
    std::uint64_t generation, PreparedVulkanTransfer transfer) noexcept
    : identity_(std::move(identity)), slot_(slot), generation_(generation),
      transfer_(std::move(transfer)), consumed_(false) {}
SchedulerVulkanTransferClaim::SchedulerVulkanTransferClaim(
    SchedulerVulkanTransferClaim &&other) noexcept
    : identity_(std::move(other.identity_)), slot_(other.slot_),
      generation_(other.generation_), transfer_(std::move(other.transfer_)),
      consumed_(other.consumed_) {
  other.consumed_ = true;
}
SchedulerVulkanTransferClaim &SchedulerVulkanTransferClaim::operator=(
    SchedulerVulkanTransferClaim &&other) noexcept {
  if (this == &other)
    return *this;
  if (!consumed_)
    admitted_fault();
  identity_ = std::move(other.identity_);
  slot_ = other.slot_;
  generation_ = other.generation_;
  transfer_ = std::move(other.transfer_);
  consumed_ = other.consumed_;
  other.consumed_ = true;
  return *this;
}
SchedulerVulkanTransferClaim::~SchedulerVulkanTransferClaim() {
  if (!consumed_)
    admitted_fault();
}
SchedulerVulkanTransferClaim::operator bool() const noexcept {
  return !consumed_;
}
const SchedulerVulkanTransferIdentity &
SchedulerVulkanTransferClaim::identity() const noexcept {
  if (consumed_)
    admitted_fault();
  return identity_;
}

SchedulerVulkanTransferExecutionCompletion
SchedulerVulkanTransferClaim::execute() noexcept {
  if (consumed_ || !transfer_)
    admitted_fault();
  const auto outcome = transfer_.execute();
  VulkanTransferCompletion completion;
  if (outcome == PreparedVulkanTransferOutcome::Success)
    completion = transfer_.take_completion();
  else
    transfer_ = {};
  consumed_ = true;
  return SchedulerVulkanTransferExecutionCompletion(
      identity_, slot_, generation_, outcome, std::move(completion));
}

SchedulerVulkanTransferExecutionCompletion::
    SchedulerVulkanTransferExecutionCompletion(
        SchedulerVulkanTransferIdentity identity, std::size_t slot,
        std::uint64_t generation, PreparedVulkanTransferOutcome outcome,
        VulkanTransferCompletion completion) noexcept
    : identity_(std::move(identity)), slot_(slot), generation_(generation),
      outcome_(outcome), completion_(std::move(completion)), consumed_(false) {}
SchedulerVulkanTransferExecutionCompletion::
    SchedulerVulkanTransferExecutionCompletion(
        SchedulerVulkanTransferExecutionCompletion &&other) noexcept
    : identity_(std::move(other.identity_)), slot_(other.slot_),
      generation_(other.generation_), outcome_(other.outcome_),
      completion_(std::move(other.completion_)), consumed_(other.consumed_) {
  other.consumed_ = true;
}
SchedulerVulkanTransferExecutionCompletion &
SchedulerVulkanTransferExecutionCompletion::operator=(
    SchedulerVulkanTransferExecutionCompletion &&other) noexcept {
  if (this == &other)
    return *this;
  if (!consumed_)
    admitted_fault();
  identity_ = std::move(other.identity_);
  slot_ = other.slot_;
  generation_ = other.generation_;
  outcome_ = other.outcome_;
  completion_ = std::move(other.completion_);
  consumed_ = other.consumed_;
  other.consumed_ = true;
  return *this;
}
SchedulerVulkanTransferExecutionCompletion::
    ~SchedulerVulkanTransferExecutionCompletion() {
  if (!consumed_)
    admitted_fault();
}
SchedulerVulkanTransferExecutionCompletion::operator bool() const noexcept {
  return !consumed_;
}
const SchedulerVulkanTransferIdentity &
SchedulerVulkanTransferExecutionCompletion::identity() const noexcept {
  if (consumed_)
    admitted_fault();
  return identity_;
}

SchedulerVulkanComputeClaim::SchedulerVulkanComputeClaim(
    PhysicalGemmCompletion identity, std::size_t slot, std::uint64_t generation,
    const PhysicalGemmOperation *operation,
    const SchedulerVulkanComputeBinding *binding,
    const SchedulerVisibleVulkanTransferAuthority *authority) noexcept
    : identity_(std::move(identity)), slot_(slot), generation_(generation),
      operation_(operation), binding_(binding), authority_(authority),
      consumed_(false) {}
SchedulerVulkanComputeClaim::SchedulerVulkanComputeClaim(
    SchedulerVulkanComputeClaim &&other) noexcept
    : identity_(other.identity_), slot_(other.slot_),
      generation_(other.generation_), operation_(other.operation_),
      binding_(other.binding_), authority_(other.authority_),
      consumed_(other.consumed_) {
  other.consumed_ = true;
  other.operation_ = nullptr;
  other.binding_ = nullptr;
  other.authority_ = nullptr;
}
SchedulerVulkanComputeClaim &SchedulerVulkanComputeClaim::operator=(
    SchedulerVulkanComputeClaim &&other) noexcept {
  if (this == &other)
    return *this;
  if (!consumed_)
    admitted_fault();
  identity_ = other.identity_;
  slot_ = other.slot_;
  generation_ = other.generation_;
  operation_ = other.operation_;
  binding_ = other.binding_;
  authority_ = other.authority_;
  consumed_ = other.consumed_;
  other.consumed_ = true;
  other.operation_ = nullptr;
  other.binding_ = nullptr;
  other.authority_ = nullptr;
  return *this;
}
SchedulerVulkanComputeClaim::~SchedulerVulkanComputeClaim() {
  if (!consumed_)
    admitted_fault();
}
SchedulerVulkanComputeClaim::operator bool() const noexcept {
  return !consumed_;
}
PhysicalGemmCompletion SchedulerVulkanComputeClaim::identity() const noexcept {
  if (consumed_)
    admitted_fault();
  return identity_;
}
const PhysicalGemmOperation &
SchedulerVulkanComputeClaim::operation() const noexcept {
  if (consumed_ || !operation_)
    admitted_fault();
  return *operation_;
}
const SchedulerVulkanComputeBinding &
SchedulerVulkanComputeClaim::binding() const noexcept {
  if (consumed_ || !binding_)
    admitted_fault();
  return *binding_;
}
std::uint64_t SchedulerVulkanComputeClaim::runtime_identity() const noexcept {
  if (consumed_ || !binding_ || !binding_->runtime)
    admitted_fault();
  return binding_->runtime->runtime_identity();
}
bool SchedulerVulkanComputeClaim::issued_by(
    const SchedulerVisibleVulkanTransferAuthority &authority) const noexcept {
  if (consumed_)
    admitted_fault();
  return authority_ == &authority;
}
SchedulerVulkanComputeCompletion
SchedulerVulkanComputeClaim::complete() noexcept {
  if (consumed_)
    admitted_fault();
  consumed_ = true;
  operation_ = nullptr;
  binding_ = nullptr;
  auto *authority = authority_;
  authority_ = nullptr;
  return SchedulerVulkanComputeCompletion(identity_, slot_, generation_,
                                          authority);
}

SchedulerVulkanComputeCompletion::SchedulerVulkanComputeCompletion(
    PhysicalGemmCompletion identity, std::size_t slot, std::uint64_t generation,
    const SchedulerVisibleVulkanTransferAuthority *authority) noexcept
    : identity_(std::move(identity)), slot_(slot), generation_(generation),
      authority_(authority), consumed_(false) {}
SchedulerVulkanComputeCompletion::SchedulerVulkanComputeCompletion(
    SchedulerVulkanComputeCompletion &&other) noexcept
    : identity_(other.identity_), slot_(other.slot_),
      generation_(other.generation_), authority_(other.authority_),
      consumed_(other.consumed_) {
  other.consumed_ = true;
  other.authority_ = nullptr;
}
SchedulerVulkanComputeCompletion &SchedulerVulkanComputeCompletion::operator=(
    SchedulerVulkanComputeCompletion &&other) noexcept {
  if (this == &other)
    return *this;
  if (!consumed_)
    admitted_fault();
  identity_ = other.identity_;
  slot_ = other.slot_;
  generation_ = other.generation_;
  authority_ = other.authority_;
  consumed_ = other.consumed_;
  other.consumed_ = true;
  other.authority_ = nullptr;
  return *this;
}
SchedulerVulkanComputeCompletion::~SchedulerVulkanComputeCompletion() {
  if (!consumed_)
    admitted_fault();
}
SchedulerVulkanComputeCompletion::operator bool() const noexcept {
  return !consumed_;
}
PhysicalGemmCompletion
SchedulerVulkanComputeCompletion::identity() const noexcept {
  if (consumed_)
    admitted_fault();
  return identity_;
}

SchedulerVisibleVulkanTransferAuthority::
    SchedulerVisibleVulkanTransferAuthority(
        SchedulerVulkanTransferLimits limits)
    : limits_(limits), slots_(limits.operations),
      ready_(limits.ready_transfers), ready_scratch_(limits.ready_transfers),
      mailbox_(limits.completion_mailbox_entries) {
  if (limits.operations == 0 || limits.prepared_transfers == 0 ||
      limits.ready_transfers == 0 || limits.claimed_transfers == 0 ||
      limits.retained_completions == 0 || limits.dependency_records == 0 ||
      limits.completion_mailbox_entries == 0 ||
      limits.retained_transfer_bytes == 0)
    throw std::invalid_argument(
        "scheduler Vulkan transfer limits must all be positive");
  counts_.accepting = true;
}

SchedulerVisibleVulkanTransferAuthority::
    ~SchedulerVisibleVulkanTransferAuthority() {
  const auto value = snapshot();
  if (value.operations != 0 || value.claimed_transfers != 0 ||
      value.retained_completions != 0 || value.compute_claimed != 0)
    admitted_fault();
}

PreparedSchedulerVulkanTransferChain
SchedulerVisibleVulkanTransferAuthority::prepare(
    SchedulerVulkanTransferChainPreparation preparation) const {
  preparation.operation.validate();
  auto state = std::make_unique<PreparedSchedulerVulkanTransferChain::State>();
  state->operation = std::move(preparation.operation);
  if (state->operation.compatibility.domain != ServingExecutionDomain::Device ||
      !state->operation.compatibility.place.is_gpu() ||
      !state->operation.compatibility.place.is_local_only())
    throw std::invalid_argument(
        "scheduler Vulkan transfer operation must target one local device");
  if (preparation.compute) {
    auto &compute = *preparation.compute;
    if (!compute.runtime ||
        compute.runtime->place() != state->operation.compatibility.place)
      throw std::invalid_argument(
          "scheduler compute runtime does not match exact device");
    validate_compute_storage(state->operation.input, compute.input_storage,
                             compute.runtime,
                             "scheduler compute input storage mismatch");
    validate_compute_storage(state->operation.compatibility.weight,
                             compute.weight_storage, compute.runtime,
                             "scheduler compute weight storage mismatch");
    validate_compute_storage(state->operation.output, compute.output_storage,
                             compute.runtime,
                             "scheduler compute output storage mismatch");
    if (static_cast<bool>(state->operation.compatibility.bias) !=
        static_cast<bool>(compute.bias_storage))
      throw std::invalid_argument("scheduler compute bias storage mismatch");
    if (compute.bias_storage)
      validate_compute_storage(*state->operation.compatibility.bias,
                               *compute.bias_storage, compute.runtime,
                               "scheduler compute bias storage mismatch");
    state->runtime = compute.runtime;
    state->compute.emplace(std::move(compute));
  }

  const auto prepare_transfer =
      [&](const PhysicalBridgeTransfer &bridge,
          SchedulerVulkanTransferBinding binding,
          SchedulerVulkanTransferDirection direction) {
        if (binding.transfer_identity == 0 ||
            binding.dependency_identity == 0 || !binding.source_storage ||
            !binding.destination_storage)
          throw std::invalid_argument("invalid scheduler transfer binding");
        PreparedSchedulerVulkanTransferChain::State::Transfer transfer;
        transfer.identity = {state->operation.request,
                             state->operation.job,
                             state->operation.unit,
                             state->operation.operation,
                             state->operation.request_epoch,
                             binding.transfer_identity,
                             binding.dependency_identity,
                             direction,
                             state->operation.compatibility.place};
        transfer.bridge = bridge;
        transfer.source_storage = std::move(binding.source_storage);
        transfer.destination_storage = std::move(binding.destination_storage);
        auto &device_storage =
            direction == SchedulerVulkanTransferDirection::HostToDevice
                ? transfer.destination_storage
                : transfer.source_storage;
        if (!device_storage->is_vulkan_storage())
          throw std::invalid_argument(
              "scheduler transfer device storage is not Vulkan storage");
        transfer.runtime = device_storage->vulkan_buffer().runtime();
        if (!transfer.runtime ||
            transfer.runtime->place() != state->operation.compatibility.place)
          throw std::invalid_argument(
              "scheduler transfer runtime does not match exact device");
        if (state->runtime && !same_owner(state->runtime, transfer.runtime))
          throw std::invalid_argument(
              "scheduler transfer chain mixes Vulkan runtimes");
        state->runtime = transfer.runtime;
        PreparedVulkanTransferRequest request;
        request.bridge = bridge;
        request.source_storage = transfer.source_storage;
        request.destination_storage = transfer.destination_storage;
        request.semantic_identity =
            state->operation.compatibility.prepared_semantic_identity;
        request.operation_identity = binding.transfer_identity;
        request.test_control = binding.test_control;
        transfer.prepared.emplace(
            PreparedVulkanTransfer::prepare(std::move(request)));
        transfer.cancellation = transfer.prepared->cancellation_authority();
        auto transfer_bytes =
            checked_add(bridge.source.size_bytes, bridge.destination.size_bytes,
                        "scheduler transfer retained byte count overflows");
        if (transfer.prepared->uses_staging())
          transfer_bytes = checked_add(
              transfer_bytes, bridge.source.size_bytes,
              "scheduler transfer retained staging byte count overflows");
        state->retained_bytes =
            checked_add(state->retained_bytes, transfer_bytes,
                        "scheduler transfer retained byte count overflows");
        ++state->transfer_count;
        return transfer;
      };

  if (state->operation.input_transfer) {
    if (!preparation.input)
      throw std::invalid_argument("input transfer binding is missing");
    state->input.emplace(prepare_transfer(
        *state->operation.input_transfer, std::move(*preparation.input),
        SchedulerVulkanTransferDirection::HostToDevice));
  } else if (preparation.input) {
    throw std::invalid_argument("resident input has a transfer binding");
  }
  if (state->operation.output_transfer) {
    if (!preparation.output)
      throw std::invalid_argument("output transfer binding is missing");
    state->output.emplace(prepare_transfer(
        *state->operation.output_transfer, std::move(*preparation.output),
        SchedulerVulkanTransferDirection::DeviceToHost));
  } else if (preparation.output) {
    throw std::invalid_argument("resident output has a transfer binding");
  }
  if (state->input && state->output &&
      state->input->identity.transfer_identity ==
          state->output->identity.transfer_identity)
    throw std::invalid_argument("scheduler transfer identity is duplicated");
  return PreparedSchedulerVulkanTransferChain(std::move(state));
}

bool SchedulerVisibleVulkanTransferAuthority::can_publish_locked(
    const PreparedSchedulerVulkanTransferChain::State &state) const noexcept {
  const auto fits = [](std::size_t used, std::size_t incoming,
                       std::size_t limit) {
    return used <= limit && incoming <= limit - used;
  };
  return fits(counts_.operations, 1, limits_.operations) &&
         fits(counts_.prepared_transfers, state.transfer_count,
              limits_.prepared_transfers) &&
         fits(counts_.prepared_transfers, state.transfer_count,
              limits_.ready_transfers) &&
         fits(counts_.prepared_transfers, state.transfer_count,
              limits_.claimed_transfers) &&
         fits(counts_.prepared_transfers, state.transfer_count,
              limits_.retained_completions) &&
         fits(counts_.dependency_records, state.transfer_count,
              limits_.dependency_records) &&
         fits(counts_.prepared_transfers, state.transfer_count,
              limits_.completion_mailbox_entries) &&
         fits(counts_.retained_transfer_bytes, state.retained_bytes,
              limits_.retained_transfer_bytes);
}

bool SchedulerVisibleVulkanTransferAuthority::fits_empty_locked(
    const PreparedSchedulerVulkanTransferChain::State &state) const noexcept {
  return limits_.operations >= 1 &&
         limits_.prepared_transfers >= state.transfer_count &&
         limits_.ready_transfers >= state.transfer_count &&
         limits_.claimed_transfers >= state.transfer_count &&
         limits_.retained_completions >= state.transfer_count &&
         limits_.dependency_records >= state.transfer_count &&
         limits_.completion_mailbox_entries >= state.transfer_count &&
         limits_.retained_transfer_bytes >= state.retained_bytes;
}

void SchedulerVisibleVulkanTransferAuthority::validate_unique_locked(
    const PreparedSchedulerVulkanTransferChain::State &incoming) const {
  for (const auto &slot : slots_) {
    if (!slot.state)
      continue;
    if (slot.state->operation.operation == incoming.operation.operation)
      throw std::invalid_argument(
          "scheduler Vulkan operation identity is already admitted");
    const auto duplicate_transfer = [&](const auto &record) {
      if (!record)
        return false;
      const auto identity = record->identity.transfer_identity;
      return (incoming.input &&
              incoming.input->identity.transfer_identity == identity) ||
             (incoming.output &&
              incoming.output->identity.transfer_identity == identity);
    };
    if (duplicate_transfer(slot.state->input) ||
        duplicate_transfer(slot.state->output))
      throw std::invalid_argument(
          "scheduler Vulkan transfer identity is already admitted");
  }
}

SchedulerVulkanPublishStatus
SchedulerVisibleVulkanTransferAuthority::try_publish(
    PreparedSchedulerVulkanTransferChain &prepared) {
  if (!prepared)
    throw std::invalid_argument("scheduler transfer chain is empty");
  std::lock_guard lock(mutex_);
  if (!accepting_)
    return SchedulerVulkanPublishStatus::Stopped;
  validate_unique_locked(*prepared.state_);
  if (!fits_empty_locked(*prepared.state_))
    return SchedulerVulkanPublishStatus::CapacityExceeded;
  if (!can_publish_locked(*prepared.state_))
    return SchedulerVulkanPublishStatus::Backpressured;
  return publish_locked(prepared);
}

void SchedulerVisibleVulkanTransferAuthority::reserve_operation_capacity(
    std::size_t operations) {
  // Slot indices and separately owned chain states survive vector relocation.
  // The existing authority mutex serializes O(operation capacity) host-only
  // growth with publication and completion. No GPU work is performed here.
  std::lock_guard lock(mutex_);
  if (operations <= limits_.operations)
    return;
  slots_.resize(operations);
  limits_.operations = operations;
  capacity_changed_.notify_all();
}

SchedulerVulkanPublishStatus
SchedulerVisibleVulkanTransferAuthority::publish_wait(
    PreparedSchedulerVulkanTransferChain &prepared) {
  if (!prepared)
    throw std::invalid_argument("scheduler transfer chain is empty");
  std::unique_lock lock(mutex_);
  if (!accepting_)
    return SchedulerVulkanPublishStatus::Stopped;
  validate_unique_locked(*prepared.state_);
  if (!fits_empty_locked(*prepared.state_))
    return SchedulerVulkanPublishStatus::CapacityExceeded;
  const auto ready = [&] {
    return !accepting_ || can_publish_locked(*prepared.state_);
  };
  CpuAsyncExecutionRuntime::blocking_wait_current(
      ready, [&] { capacity_changed_.wait(lock, ready); });
  if (!accepting_)
    return SchedulerVulkanPublishStatus::Stopped;
  validate_unique_locked(*prepared.state_);
  return publish_locked(prepared);
}

SchedulerVulkanPublishStatus
SchedulerVisibleVulkanTransferAuthority::publish_locked(
    PreparedSchedulerVulkanTransferChain &prepared) noexcept {
  std::size_t slot_index = slots_.size();
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    if (!slots_[index].state) {
      slot_index = index;
      break;
    }
  }
  if (slot_index == slots_.size())
    admitted_fault();
  auto &slot = slots_[slot_index];
  slot.generation = next_generation_++;
  if (slot.generation == 0 || next_generation_ == 0)
    admitted_fault();
  slot.state = std::move(prepared.state_);
  auto &state = *slot.state;
  ++counts_.operations;
  counts_.prepared_transfers += state.transfer_count;
  counts_.dependency_records += state.transfer_count;
  counts_.retained_transfer_bytes += state.retained_bytes;
  if (state.input) {
    state.input->state =
        PreparedSchedulerVulkanTransferChain::State::TransferState::Ready;
    enqueue_ready_locked(slot_index, false);
  } else {
    state.compute_ready = true;
    state.compute_ready_sequence = next_compute_ready_sequence_++;
    if (state.compute_ready_sequence == 0 || next_compute_ready_sequence_ == 0)
      admitted_fault();
    ++counts_.compute_ready;
  }
  return SchedulerVulkanPublishStatus::Published;
}

void SchedulerVisibleVulkanTransferAuthority::enqueue_ready_locked(
    std::size_t slot, bool output) noexcept {
  compact_ready_locked();
  if (ready_count_ == ready_.size())
    admitted_fault();
  ready_[ready_count_++] = {slot, slots_[slot].generation, output, true};
  ++counts_.ready_transfers;
}

void SchedulerVisibleVulkanTransferAuthority::compact_ready_locked() noexcept {
  std::size_t count = 0;
  for (std::size_t offset = 0; offset < ready_count_; ++offset) {
    auto &entry = ready_[(ready_head_ + offset) % ready_.size()];
    if (entry.valid)
      ready_scratch_[count++] = entry;
    entry = {};
  }
  ready_.swap(ready_scratch_);
  for (std::size_t index = 0; index < ready_scratch_.size(); ++index)
    ready_scratch_[index] = {};
  ready_head_ = 0;
  ready_count_ = count;
}

std::optional<SchedulerVulkanTransferClaim>
SchedulerVisibleVulkanTransferAuthority::claim_ready_locked(
    std::optional<std::uint64_t> exact) noexcept {
  compact_ready_locked();
  std::size_t chosen = ready_count_;
  for (std::size_t index = 0; index < ready_count_; ++index) {
    const auto &entry = ready_[index];
    const auto &state = *slots_[entry.slot].state;
    const auto &record = entry.output ? *state.output : *state.input;
    if (!exact || record.identity.transfer_identity == *exact) {
      chosen = index;
      break;
    }
  }
  if (chosen == ready_count_) {
    if (exact)
      admitted_fault();
    return std::nullopt;
  }
  const auto entry = ready_[chosen];
  for (std::size_t index = chosen + 1; index < ready_count_; ++index)
    ready_[index - 1] = ready_[index];
  ready_[--ready_count_] = {};
  --counts_.ready_transfers;
  auto &state = *slots_[entry.slot].state;
  auto &record = entry.output ? *state.output : *state.input;
  if (record.state !=
          PreparedSchedulerVulkanTransferChain::State::TransferState::Ready ||
      !record.prepared)
    admitted_fault();
  record.state =
      PreparedSchedulerVulkanTransferChain::State::TransferState::Claimed;
  ++counts_.claimed_transfers;
  return SchedulerVulkanTransferClaim(record.identity, entry.slot,
                                      entry.generation,
                                      std::move(*record.prepared));
}

std::optional<SchedulerVulkanTransferClaim>
SchedulerVisibleVulkanTransferAuthority::claim_next_transfer() noexcept {
  std::lock_guard lock(mutex_);
  return claim_ready_locked(std::nullopt);
}

SchedulerVulkanTransferClaim
SchedulerVisibleVulkanTransferAuthority::claim_transfer_exact(
    std::uint64_t transfer_identity) noexcept {
  if (transfer_identity == 0)
    admitted_fault();
  std::lock_guard lock(mutex_);
  auto claim = claim_ready_locked(transfer_identity);
  if (!claim)
    admitted_fault();
  return std::move(*claim);
}

void SchedulerVisibleVulkanTransferAuthority::observe(
    SchedulerVulkanTransferExecutionCompletion completion) noexcept {
  if (!completion)
    admitted_fault();
  std::lock_guard lock(mutex_);
  if (completion.slot_ >= slots_.size())
    admitted_fault();
  auto &slot = slots_[completion.slot_];
  if (!slot.state || slot.generation != completion.generation_)
    admitted_fault();
  auto &state = *slot.state;
  const bool output = completion.identity_.direction ==
                      SchedulerVulkanTransferDirection::DeviceToHost;
  auto &record = output ? state.output : state.input;
  if (!record ||
      record->state !=
          PreparedSchedulerVulkanTransferChain::State::TransferState::Claimed ||
      !(record->identity == completion.identity_))
    admitted_fault();
  if (completion.outcome_ == PreparedVulkanTransferOutcome::Success) {
    if (!completion.completion_ ||
        completion.completion_.semantic_identity() !=
            state.operation.compatibility.prepared_semantic_identity ||
        completion.completion_.operation_identity() !=
            record->identity.transfer_identity ||
        completion.completion_.size_bytes() != record->bridge.source.size_bytes)
      admitted_fault();
  } else if (completion.completion_) {
    admitted_fault();
  }
  if (mailbox_count_ == mailbox_.size())
    admitted_fault();
  record->state =
      PreparedSchedulerVulkanTransferChain::State::TransferState::Completed;
  --counts_.claimed_transfers;
  mailbox_[(mailbox_head_ + mailbox_count_) % mailbox_.size()]
      .completion.emplace(std::move(completion));
  ++mailbox_count_;
  ++counts_.completion_mailbox_entries;
  ++counts_.retained_completions;
}

std::optional<SchedulerVisibleVulkanTransferAuthority::Delivery>
SchedulerVisibleVulkanTransferAuthority::settle_mailbox_locked(
    std::optional<std::uint64_t> exact) noexcept {
  if (mailbox_count_ == 0)
    admitted_fault();
  std::size_t selected = mailbox_count_;
  for (std::size_t index = 0; index < mailbox_count_; ++index) {
    auto &value =
        *mailbox_[(mailbox_head_ + index) % mailbox_.size()].completion;
    if (!exact || value.identity_.transfer_identity == *exact) {
      selected = index;
      break;
    }
  }
  if (selected == mailbox_count_)
    admitted_fault();
  const auto position = (mailbox_head_ + selected) % mailbox_.size();
  auto completion = std::move(*mailbox_[position].completion);
  mailbox_[position].completion.reset();
  for (std::size_t index = selected + 1; index < mailbox_count_; ++index) {
    const auto from = (mailbox_head_ + index) % mailbox_.size();
    const auto to = (mailbox_head_ + index - 1) % mailbox_.size();
    mailbox_[to].completion = std::move(mailbox_[from].completion);
    mailbox_[from].completion.reset();
  }
  --mailbox_count_;
  --counts_.completion_mailbox_entries;
  --counts_.retained_completions;

  if (completion.slot_ >= slots_.size())
    admitted_fault();
  auto &slot = slots_[completion.slot_];
  if (!slot.state || slot.generation != completion.generation_)
    admitted_fault();
  auto &state = *slot.state;
  const bool output = completion.identity_.direction ==
                      SchedulerVulkanTransferDirection::DeviceToHost;
  auto &record = output ? state.output : state.input;
  if (!record ||
      record->state != PreparedSchedulerVulkanTransferChain::State::
                           TransferState::Completed ||
      !(record->identity == completion.identity_))
    admitted_fault();

  if (completion.outcome_ == PreparedVulkanTransferOutcome::Cancelled) {
    state.cancelled = true;
    record->state =
        PreparedSchedulerVulkanTransferChain::State::TransferState::Settled;
    completion.consumed_ = true;
    release_slot_locked(completion.slot_);
    return std::nullopt;
  }
  completion.completion_.acknowledge();
  completion.consumed_ = true;
  record->state =
      PreparedSchedulerVulkanTransferChain::State::TransferState::Settled;
  if (state.cancelled) {
    release_slot_locked(completion.slot_);
  } else if (!output) {
    if (state.compute_ready || state.compute_claimed || state.compute_completed)
      admitted_fault();
    state.compute_ready = true;
    state.compute_ready_sequence = next_compute_ready_sequence_++;
    if (state.compute_ready_sequence == 0 || next_compute_ready_sequence_ == 0)
      admitted_fault();
    ++counts_.compute_ready;
  } else {
    if (!state.compute_completed)
      admitted_fault();
    Delivery delivery{state.operation.completion_route,
                      completion_identity(state.operation)};
    ++counts_.delivered;
    release_slot_locked(completion.slot_);
    capacity_changed_.notify_all();
    return delivery;
  }
  capacity_changed_.notify_all();
  return std::nullopt;
}

void SchedulerVisibleVulkanTransferAuthority::
    settle_next_completion() noexcept {
  std::optional<Delivery> delivery;
  {
    std::lock_guard lock(mutex_);
    delivery = settle_mailbox_locked(std::nullopt);
  }
  if (delivery)
    delivery->route->deliver(delivery->completion);
}
void SchedulerVisibleVulkanTransferAuthority::settle_transfer_exact(
    std::uint64_t transfer_identity) noexcept {
  std::optional<Delivery> delivery;
  {
    std::lock_guard lock(mutex_);
    delivery = settle_mailbox_locked(transfer_identity);
  }
  if (delivery)
    delivery->route->deliver(delivery->completion);
}

std::optional<SchedulerVulkanComputeClaim>
SchedulerVisibleVulkanTransferAuthority::claim_next_compute() noexcept {
  std::lock_guard lock(mutex_);
  std::size_t selected = slots_.size();
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    auto &slot = slots_[index];
    if (!slot.state || !slot.state->compute_ready)
      continue;
    if (selected == slots_.size() ||
        slot.state->compute_ready_sequence <
            slots_[selected].state->compute_ready_sequence)
      selected = index;
  }
  if (selected == slots_.size())
    return std::nullopt;
  auto &slot = slots_[selected];
  auto &state = *slot.state;
  state.compute_ready = false;
  state.compute_claimed = true;
  --counts_.compute_ready;
  ++counts_.compute_claimed;
  return SchedulerVulkanComputeClaim(
      completion_identity(state.operation), selected, slot.generation,
      &state.operation, state.compute ? &*state.compute : nullptr, this);
}

SchedulerVulkanComputeClaim
SchedulerVisibleVulkanTransferAuthority::claim_compute_exact(
    ServingOperationId operation) noexcept {
  std::lock_guard lock(mutex_);
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    auto &slot = slots_[index];
    if (!slot.state || slot.state->operation.operation != operation)
      continue;
    if (!slot.state->compute_ready)
      admitted_fault();
    auto &state = *slot.state;
    state.compute_ready = false;
    state.compute_claimed = true;
    --counts_.compute_ready;
    ++counts_.compute_claimed;
    return SchedulerVulkanComputeClaim(
        completion_identity(state.operation), index, slot.generation,
        &state.operation, state.compute ? &*state.compute : nullptr, this);
  }
  admitted_fault();
}

void SchedulerVisibleVulkanTransferAuthority::accept_compute(
    SchedulerVulkanComputeCompletion completion) noexcept {
  if (!completion)
    admitted_fault();
  std::optional<Delivery> delivery;
  {
    std::lock_guard lock(mutex_);
    if (completion.authority_ != this || completion.slot_ >= slots_.size())
      admitted_fault();
    auto &slot = slots_[completion.slot_];
    if (!slot.state || slot.generation != completion.generation_)
      admitted_fault();
    auto &state = *slot.state;
    if (!state.compute_claimed || state.compute_completed ||
        !same_completion(completion.identity_,
                         completion_identity(state.operation)))
      admitted_fault();
    state.compute_claimed = false;
    state.compute_completed = true;
    --counts_.compute_claimed;
    completion.consumed_ = true;
    completion.authority_ = nullptr;
    if (state.cancelled) {
      release_slot_locked(completion.slot_);
    } else if (state.output) {
      if (state.output->state !=
          PreparedSchedulerVulkanTransferChain::State::TransferState::Pending)
        admitted_fault();
      state.output->state =
          PreparedSchedulerVulkanTransferChain::State::TransferState::Ready;
      enqueue_ready_locked(completion.slot_, true);
    } else {
      delivery.emplace(Delivery{state.operation.completion_route,
                                completion_identity(state.operation)});
      ++counts_.delivered;
      release_slot_locked(completion.slot_);
    }
    capacity_changed_.notify_all();
  }
  if (delivery)
    delivery->route->deliver(delivery->completion);
}

void SchedulerVisibleVulkanTransferAuthority::cancel_slot_locked(
    std::size_t slot_index) noexcept {
  auto &slot = slots_[slot_index];
  if (!slot.state)
    admitted_fault();
  auto &state = *slot.state;
  state.cancelled = true;
  bool outstanding = state.compute_claimed;
  const auto cancel_record = [&](auto &record) {
    if (!record)
      return;
    record->cancellation.request_cancel();
    if (record->state ==
        PreparedSchedulerVulkanTransferChain::State::TransferState::Ready) {
      if (!record->prepared)
        admitted_fault();
      record->state =
          PreparedSchedulerVulkanTransferChain::State::TransferState::Settled;
      for (auto &entry : ready_) {
        if (entry.valid && entry.slot == slot_index &&
            entry.generation == slot.generation &&
            entry.output == (&record == &state.output)) {
          entry.valid = false;
          --counts_.ready_transfers;
        }
      }
    } else if (record->state == PreparedSchedulerVulkanTransferChain::State::
                                    TransferState::Claimed ||
               record->state == PreparedSchedulerVulkanTransferChain::State::
                                    TransferState::Completed) {
      outstanding = true;
    }
  };
  cancel_record(state.input);
  cancel_record(state.output);
  if (state.compute_ready) {
    state.compute_ready = false;
    --counts_.compute_ready;
  }
  if (!outstanding)
    release_slot_locked(slot_index);
}

bool SchedulerVisibleVulkanTransferAuthority::cancel(
    RequestId request, std::uint64_t request_epoch) noexcept {
  std::lock_guard lock(mutex_);
  bool cancelled = false;
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    if (!slots_[index].state)
      continue;
    const auto &operation = slots_[index].state->operation;
    if (operation.request == request &&
        operation.request_epoch == request_epoch) {
      cancel_slot_locked(index);
      cancelled = true;
    }
  }
  if (cancelled)
    capacity_changed_.notify_all();
  return cancelled;
}

void SchedulerVisibleVulkanTransferAuthority::release_slot_locked(
    std::size_t slot_index) noexcept {
  auto &slot = slots_[slot_index];
  if (!slot.state)
    admitted_fault();
  auto &state = *slot.state;
  if (state.compute_claimed)
    admitted_fault();
  const auto unsettled = [](const auto &record) {
    return record && (record->state == PreparedSchedulerVulkanTransferChain::
                                           State::TransferState::Claimed ||
                      record->state == PreparedSchedulerVulkanTransferChain::
                                           State::TransferState::Completed);
  };
  if (unsettled(state.input) || unsettled(state.output))
    admitted_fault();
  --counts_.operations;
  counts_.prepared_transfers -= state.transfer_count;
  counts_.dependency_records -= state.transfer_count;
  counts_.retained_transfer_bytes -= state.retained_bytes;
  slot.state.reset();
  compact_ready_locked();
  capacity_changed_.notify_all();
}

void SchedulerVisibleVulkanTransferAuthority::shutdown() noexcept {
  std::lock_guard lock(mutex_);
  accepting_ = false;
  counts_.accepting = false;
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    if (slots_[index].state)
      cancel_slot_locked(index);
  }
  capacity_changed_.notify_all();
}

SchedulerVulkanTransferSnapshot
SchedulerVisibleVulkanTransferAuthority::snapshot() const noexcept {
  std::lock_guard lock(mutex_);
  return counts_;
}

} // namespace vulformer

#endif
