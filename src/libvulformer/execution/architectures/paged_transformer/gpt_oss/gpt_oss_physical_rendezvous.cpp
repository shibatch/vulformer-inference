#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_physical_rendezvous_internal.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <latch>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace gpt_oss_detail {
namespace {

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

const float *read(const ModelExecutionTensorBinding &binding) {
  return reinterpret_cast<const float *>(
      binding.tensor().storage()->host_ptr() + binding.tensor().offset_bytes());
}

float *write(const ModelExecutionTensorBinding &binding) {
  return reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                   binding.tensor().offset_bytes());
}

PhysicalGemmOperation
make_physical_operation_impl(const ServingOperation &serving, std::size_t rows,
                             PreparedPhysicalProjection &prepared,
                             std::size_t row_offset) {
  if (!rows || !prepared.backend || !prepared.route || !prepared.direct_claim ||
      !prepared.batcher_round ||
      serving.unit_identity.unit_index !=
          prepared.compatibility.execution_unit)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  prepared.route->bind(serving);
  auto input = prepared.input;
  auto output = prepared.output;
  const auto input_element_bytes =
      physical_gemm_dtype_size(prepared.compatibility.input_dtype);
  const auto output_element_bytes =
      physical_gemm_dtype_size(prepared.compatibility.output_dtype);
  const auto input_offset_bytes = checked_multiply(
      checked_multiply(row_offset, prepared.compatibility.k,
                       "GPT-OSS physical input offset overflow"),
      input_element_bytes, "GPT-OSS physical input offset overflow");
  const auto output_offset_bytes = checked_multiply(
      checked_multiply(row_offset, prepared.compatibility.n,
                       "GPT-OSS physical output offset overflow"),
      output_element_bytes, "GPT-OSS physical output offset overflow");
  const auto input_bytes =
      checked_multiply(checked_multiply(rows, prepared.compatibility.k,
                                        "GPT-OSS physical input overflow"),
                       input_element_bytes, "GPT-OSS physical input overflow");
  const auto output_bytes = checked_multiply(
      checked_multiply(rows, prepared.compatibility.n,
                       "GPT-OSS physical output overflow"),
      output_element_bytes, "GPT-OSS physical output overflow");
  if (input_offset_bytes > input.size_bytes ||
      input_bytes > input.size_bytes - input_offset_bytes ||
      output_offset_bytes > output.size_bytes ||
      output_bytes > output.size_bytes - output_offset_bytes)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  input.offset_bytes = checked_add(input.offset_bytes, input_offset_bytes,
                                   "GPT-OSS physical input offset overflow");
  input.host_data += input_offset_bytes;
  output.offset_bytes = checked_add(output.offset_bytes, output_offset_bytes,
                                    "GPT-OSS physical output offset overflow");
  output.host_data += output_offset_bytes;
  input.size_bytes = input_bytes;
  output.size_bytes = output_bytes;
  return PhysicalGemmOperation{serving.request,
                               serving.job,
                               serving.unit_identity,
                               serving.operation,
                               serving.request_epoch,
                               std::move(prepared.compatibility),
                               rows,
                               std::move(input),
                               std::move(output),
                               prepared.backend,
                               prepared.route};
}

} // namespace

PhysicalGemmOperation
make_physical_operation(const ServingOperation &serving, std::size_t rows,
                        PreparedPhysicalProjection &prepared,
                        std::size_t row_offset) {
  return make_physical_operation_impl(serving, rows, prepared, row_offset);
}

void BoundCompletionRoute::bind(const ServingOperation &operation) {
  if (bound_ || delivered_)
    throw std::logic_error("GPT-OSS physical completion route rebound");
  request_ = operation.request;
  job_ = operation.job;
  unit_ = operation.unit_identity;
  operation_ = operation.operation;
  request_epoch_ = operation.request_epoch;
  bound_ = true;
}

void BoundCompletionRoute::deliver(
    const PhysicalGemmCompletion &completion) noexcept {
  if (!bound_ || delivered_ || completion.request != request_ ||
      completion.job != job_ || completion.unit != unit_ ||
      completion.operation != operation_ ||
      completion.request_epoch != request_epoch_)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  delivered_ = true;
}

PhysicalStorageRange
physical_range(const ModelExecutionTensorBinding &binding) {
  auto storage = binding.tensor().storage();
  if (!storage || !storage->is_host_storage())
    throw std::invalid_argument("GPT-OSS physical tensor is not host storage");
  auto *base = const_cast<std::byte *>(
      static_cast<const TensorStorage &>(*storage).host_ptr());
  std::shared_ptr<void> owner(storage, base);
  return {std::move(owner),
          base ? base + binding.tensor().offset_bytes() : nullptr,
          binding.tensor().offset_bytes(),
          binding.tensor().desc().byte_size,
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(storage.get())),
          PhysicalStorageKind::Host};
}

void prepare_expert_order(
    LayerPlan &layer,
    std::span<VulkanExpertSelectedRow> packed_row_map) noexcept {
  const auto &routed = *layer.routed;
  const auto &config = routed.config();
  const auto choices = static_cast<std::size_t>(config.rows) * config.top_k;
  plan_expert_order(routed, routed.logical_to_physical(), layer.packed_choices,
                    layer.expert_offsets, layer.expert_cursors);
  if (packed_row_map.size() != choices)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  const auto ids = routed.workspace().selected_logical_experts.values();
  for (std::size_t packed = 0; packed < choices; ++packed) {
    const auto choice = layer.packed_choices[packed];
    const auto logical = static_cast<std::size_t>(ids[choice]);
    packed_row_map[packed] = {
        choice / static_cast<std::size_t>(config.top_k),
        choice % static_cast<std::size_t>(config.top_k), logical,
        static_cast<std::size_t>(routed.logical_to_physical()[logical]),
        packed};
  }
  const float *input = read(routed.input());
  float *gathered = write(routed.workspace().weighted_output);
  for (std::size_t packed = 0; packed < choices; ++packed) {
    const auto row = packed_row_map[packed].logical_row;
    std::copy_n(input + row * config.hidden_width, config.hidden_width,
                gathered + packed * config.hidden_width);
  }
}

void scatter_weight_and_merge_experts(const LayerPlan &layer) noexcept {
  const auto &routed = *layer.routed;
  const auto &config = routed.config();
  const auto choices = static_cast<std::size_t>(config.rows) * config.top_k;
  apply_expert_weights_and_merge(
      routed.workspace().selected_logical_experts.values(),
      layer.packed_choices,
      std::span<const float>(read(routed.workspace().expert_output),
                             choices * config.hidden_width),
      std::span<const float>(read(routed.workspace().selected_weights),
                             choices),
      std::span<float>(write(routed.workspace().weighted_output),
                       choices * config.hidden_width),
      std::span<float>(write(routed.output()),
                       static_cast<std::size_t>(config.rows) *
                           config.hidden_width),
      static_cast<std::size_t>(config.rows),
      static_cast<std::size_t>(config.top_k),
      static_cast<std::size_t>(config.hidden_width),
      static_cast<std::size_t>(config.expert_count));
}

void activate_expert_range(const LayerPlan &layer, std::size_t begin,
                           std::size_t end) noexcept {
  const auto &routed = *layer.routed;
  const auto &config = routed.config();
  const auto choices = static_cast<std::size_t>(config.rows) * config.top_k;
  apply_swiglu(std::span<const float>(read(routed.workspace().gate_up),
                                      choices * 2 * config.intermediate_width),
               std::span<float>(write(routed.workspace().activated_gate),
                                choices * config.intermediate_width),
               std::span<float>(write(routed.workspace().gated_product),
                                choices * config.intermediate_width),
               begin, end, choices,
               static_cast<std::size_t>(config.intermediate_width),
               config.gate_limit, config.gate_alpha);
}

void execute_physical_projection(
    PhysicalGemmReadyBuckets &ready, CpuPhysicalBatcher &batcher,
    const ServingOperation &serving, std::size_t rows,
    PreparedPhysicalProjection &prepared,
    GptOssCompleteModelExecutionResult &result, GptOssM17SettlementStage stage,
    const GptOssM17BeforeSettlementHook &before_settlement,
    std::size_t row_offset) {
  auto operation = make_physical_operation(serving, rows, prepared, row_offset);
  auto claim = ready.publish_prepared_and_claim(
      std::move(prepared.direct_claim), std::move(operation));
  if (claim.members().size() != 1)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  batcher.prepare_prepared(std::move(claim), std::move(prepared.batcher_round));
  auto admission = batcher.try_admit();
  if (admission == CpuPhysicalBatcherAdmissionStatus::Backpressured)
    admission = batcher.wait_admit();
  if (admission != CpuPhysicalBatcherAdmissionStatus::Admitted)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  ++result.admitted_groups;
  if (before_settlement)
    before_settlement(stage, serving.unit_identity.unit_index);
  batcher.wait_settle();
  ++result.completed_groups;
  ++result.acknowledged_groups;
  ++result.physical_claims;
}

} // namespace gpt_oss_detail

using gpt_oss_detail::activate_expert_range;
using gpt_oss_detail::LayerPlan;
using gpt_oss_detail::prepare_expert_order;
using gpt_oss_detail::PreparedPhysicalProjection;
using gpt_oss_detail::scatter_weight_and_merge_experts;

// Coordinator implementations follow.  They consume only generation-local
// participant work and never retain request/KV or service publication state.

namespace {

std::uint64_t next_physical_membership_identity() noexcept {
  static std::atomic<std::uint64_t> next{1};
  const auto identity = next.fetch_add(1, std::memory_order_relaxed);
  if (!identity)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  return identity;
}

#ifdef VULFORMER_ENABLE_VULKAN
std::size_t rendezvous_checked_add(std::size_t left, std::size_t right,
                                   const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t rendezvous_checked_multiply(std::size_t left, std::size_t right,
                                        const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}
#endif

} // namespace

class GptOssPhysicalBatchCoordinator::Impl {
public:
  struct Slot {
    bool active = true;
    bool arrived = false;
    std::optional<PhysicalGemmOperation> operation;
    PreparedPhysicalProjection *prepared = nullptr;
    GptOssCompleteModelExecutionResult *result = nullptr;
    GptOssM17SettlementStage stage = GptOssM17SettlementStage::RoutedPhysical;
    const GptOssM17BeforeSettlementHook *before_settlement = nullptr;
    std::size_t unit = 0;
  };

  explicit Impl(std::size_t maximum_participants)
      : slots(maximum_participants), processed(maximum_participants) {
    if (!maximum_participants)
      throw std::invalid_argument("invalid GPT-OSS physical coordinator");
    group_operations.reserve(maximum_participants);
    group_slots.reserve(maximum_participants);
    for (auto &slot : slots)
      slot.active = false;
  }

  void reset(PhysicalGemmReadyBuckets &selected_ready,
             CpuPhysicalBatcher &selected_batcher, std::size_t participants,
             std::size_t maximum_packed_rows) {
    std::lock_guard lock(mutex);
    if (!participants || participants > slots.size() || !maximum_packed_rows ||
        arrived)
      throw std::invalid_argument("invalid GPT-OSS physical coordinator");
    ready = &selected_ready;
    batcher = &selected_batcher;
    limits = {participants, maximum_packed_rows};
    active = participants;
    snapshot = {};
    group_operations.clear();
    group_slots.clear();
    std::fill(processed.begin(), processed.end(), false);
    for (std::size_t index = 0; index < slots.size(); ++index) {
      slots[index] = {};
      slots[index].active = index < participants;
    }
    identity = next_physical_membership_identity();
    ++generation;
  }

  void process_ready_locked() noexcept {
    try {
      std::fill(processed.begin(), processed.end(), false);
      for (std::size_t first = 0; first < slots.size(); ++first) {
        if (!slots[first].active || !slots[first].arrived ||
            !slots[first].operation || processed[first])
          continue;
        group_operations.clear();
        group_slots.clear();
        std::size_t packed_rows = 0;
        const auto compatibility = slots[first].operation->compatibility;
        for (std::size_t candidate = first; candidate < slots.size();
             ++candidate) {
          auto &slot = slots[candidate];
          if (!slot.active || !slot.arrived || !slot.operation ||
              processed[candidate] ||
              slot.operation->compatibility != compatibility)
            continue;
          if (slot.operation->rows > limits.max_packed_rows - packed_rows)
            continue;
          packed_rows += slot.operation->rows;
          processed[candidate] = true;
          group_slots.push_back(candidate);
          group_operations.push_back(std::move(*slot.operation));
        }
        if (group_operations.empty())
          ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
        auto &leader = slots[group_slots.front()];
        if (!ready || !batcher)
          ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
        auto claim = ready->publish_prepared_and_claim(
            std::move(leader.prepared->direct_claim),
            std::span(group_operations));
        const auto member_count = claim.members().size();
        const auto total_rows = claim.total_packed_rows();
        if (member_count != group_slots.size() || total_rows != packed_rows)
          ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
        batcher->prepare_prepared(std::move(claim),
                                  std::move(leader.prepared->batcher_round));
        auto admission = batcher->try_admit();
        if (admission == CpuPhysicalBatcherAdmissionStatus::Backpressured)
          admission = batcher->wait_admit();
        if (admission != CpuPhysicalBatcherAdmissionStatus::Admitted)
          ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
        for (const auto index : group_slots) {
          const auto &slot = slots[index];
          if (slot.before_settlement && *slot.before_settlement)
            (*slot.before_settlement)(slot.stage, slot.unit);
        }
        batcher->wait_settle();
        ++leader.result->admitted_groups;
        ++leader.result->completed_groups;
        ++leader.result->acknowledged_groups;
        ++leader.result->physical_claims;
        ++snapshot.physical_claims;
        snapshot.physical_members += member_count;
        snapshot.maximum_claim_members =
            std::max(snapshot.maximum_claim_members, member_count);
        snapshot.maximum_packed_rows =
            std::max(snapshot.maximum_packed_rows, total_rows);
        if (member_count > 1)
          ++snapshot.multi_member_claims;
      }
      for (auto &slot : slots) {
        if (!slot.active)
          continue;
        if (!slot.arrived)
          ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
        slot.arrived = false;
        slot.operation.reset();
        slot.prepared = nullptr;
        slot.result = nullptr;
        slot.before_settlement = nullptr;
      }
      arrived = 0;
      ++generation;
      cv.notify_all();
    } catch (...) {
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    }
  }

  void arrive(std::size_t participant, std::uint64_t membership_identity,
              std::optional<PhysicalGemmOperation> operation,
              PreparedPhysicalProjection *prepared,
              GptOssCompleteModelExecutionResult &result,
              GptOssM17SettlementStage stage,
              const GptOssM17BeforeSettlementHook &before_settlement,
              std::size_t unit) noexcept {
    std::unique_lock lock(mutex);
    if (membership_identity != identity || participant >= slots.size() ||
        !slots[participant].active || slots[participant].arrived)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    const auto observed = generation;
    auto &slot = slots[participant];
    slot.arrived = true;
    slot.operation = std::move(operation);
    slot.prepared = prepared;
    slot.result = &result;
    slot.stage = stage;
    slot.before_settlement = &before_settlement;
    slot.unit = unit;
    ++arrived;
    if (arrived == active)
      process_ready_locked();
    else {
      const auto ready = [&] { return generation != observed; };
      CpuAsyncExecutionRuntime::blocking_wait_current(
          ready, [&] { cv.wait(lock, ready); });
    }
  }

  void drop(std::size_t participant,
            std::uint64_t membership_identity) noexcept {
    std::unique_lock lock(mutex);
    if (membership_identity != identity || participant >= slots.size() ||
        !slots[participant].active || slots[participant].arrived || !active)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    slots[participant].active = false;
    --active;
    if (active && arrived == active)
      process_ready_locked();
    else if (!active) {
      if (arrived)
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
      ++generation;
      cv.notify_all();
    }
  }

  PhysicalGemmReadyBuckets *ready = nullptr;
  CpuPhysicalBatcher *batcher = nullptr;
  PhysicalGemmCandidateLimits limits;
  std::vector<Slot> slots;
  std::vector<PhysicalGemmOperation> group_operations;
  std::vector<std::size_t> group_slots;
  std::vector<unsigned char> processed;
  std::size_t active = 0;
  std::size_t arrived = 0;
  std::uint64_t generation = 0;
  std::uint64_t identity = 0;
  mutable std::mutex mutex;
  std::condition_variable cv;
  GptOssPhysicalBatchCoordinatorSnapshot snapshot;
};

GptOssPhysicalBatchCoordinator::GptOssPhysicalBatchCoordinator(
    std::size_t maximum_participants)
    : impl_(std::make_unique<Impl>(maximum_participants)) {}

GptOssPhysicalBatchCoordinator::GptOssPhysicalBatchCoordinator(
    PhysicalGemmReadyBuckets &ready, CpuPhysicalBatcher &batcher,
    std::size_t participants, std::size_t maximum_packed_rows)
    : GptOssPhysicalBatchCoordinator(participants) {
  reset(ready, batcher, participants, maximum_packed_rows);
}
GptOssPhysicalBatchCoordinator::~GptOssPhysicalBatchCoordinator() = default;
void GptOssPhysicalBatchCoordinator::reset(PhysicalGemmReadyBuckets &ready,
                                           CpuPhysicalBatcher &batcher,
                                           std::size_t participants,
                                           std::size_t maximum_packed_rows) {
  impl_->reset(ready, batcher, participants, maximum_packed_rows);
}
GptOssPhysicalBatchCoordinatorSnapshot
GptOssPhysicalBatchCoordinator::snapshot() const noexcept {
  std::lock_guard lock(impl_->mutex);
  return impl_->snapshot;
}

void GptOssPhysicalBatchCoordinator::drop_participant(
    std::size_t participant, std::uint64_t identity) noexcept {
  impl_->drop(participant, identity);
}

std::uint64_t
GptOssPhysicalBatchCoordinator::membership_identity() const noexcept {
  return impl_->identity;
}

PhysicalGemmCandidateLimits
GptOssPhysicalBatchCoordinator::candidate_limits() const noexcept {
  return impl_->limits;
}

void GptOssPhysicalBatchCoordinator::arrive(
    std::size_t participant, std::uint64_t identity,
    std::optional<PhysicalGemmOperation> operation,
    gpt_oss_detail::PreparedPhysicalProjection *prepared,
    GptOssCompleteModelExecutionResult &result, GptOssM17SettlementStage stage,
    const GptOssM17BeforeSettlementHook &before_settlement,
    std::size_t unit) noexcept {
  impl_->arrive(participant, identity, std::move(operation), prepared, result,
                stage, before_settlement, unit);
}

#ifdef VULFORMER_ENABLE_VULKAN
class GptOssVulkanExpertBatchCoordinator::Impl {
public:
  struct Slot {
    bool active = true;
    bool arrived = false;
    bool packed = false;
    ServingOperation operation;
    std::size_t layer = 0;
    LayerPlan *plan = nullptr;
    std::span<const VulkanExpertSelectedRow> row_map;
    const GptOssModelPackage *model = nullptr;
  };

  // This value freezes the generation, layer, representation, model, and
  // exact retained member/operation associations selected under mutex.
  struct ClaimedCohort {
    std::span<Slot *const> slots;
    std::span<const ServingOperation> operations;
    std::size_t layer;
    bool packed;
    const GptOssModelPackage *model;
    const GptOssResolvedConfig *geometry;
    const TransformerVulkanBackend *runtime;
    std::uint64_t generation;
  };

  Impl(TransformerVulkanBackend &selected_backend, std::size_t participants)
      : backend(selected_backend), slots(participants) {
    if (!participants)
      throw std::invalid_argument("invalid GPT-OSS Vulkan expert participants");
    operations.reserve(participants);
    claimed_slots.reserve(participants);
    packed_members.reserve(participants);
    packed_output_members.reserve(participants);
    for (auto &group : packed_job_slots)
      group.reserve(participants);
    for (auto &slot : slots)
      slot.active = false;
  }

  void reset(std::size_t participants) {
    std::lock_guard lock(mutex);
    if (!participants || participants > slots.size() || arrived)
      throw std::invalid_argument("invalid GPT-OSS Vulkan expert participants");
    operations.clear();
    claimed_slots.clear();
    packed_members.clear();
    packed_output_members.clear();
    for (auto &group : packed_job_slots)
      group.clear();
    for (std::size_t index = 0; index < slots.size(); ++index) {
      slots[index] = {};
      slots[index].active = index < participants;
    }
    active = participants;
    identity = next_physical_membership_identity();
    ++generation;
  }

  // This phase validates every active arrival and freezes the compatible
  // cohort before any backend execution can begin.
  ClaimedCohort claim_compatible_cohort_locked() {
    operations.clear();
    claimed_slots.clear();
    std::optional<std::size_t> common_layer;
    const Slot *first_active = nullptr;
    for (auto &slot : slots) {
      if (!slot.active)
        continue;
      if (!slot.arrived)
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
      if (!first_active)
        first_active = &slot;
      if (!common_layer)
        common_layer = slot.layer;
      else if (*common_layer != slot.layer)
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
      claimed_slots.push_back(&slot);
      operations.push_back(slot.operation);
    }
    if (!first_active || !common_layer || operations.empty() ||
        operations.size() != active || claimed_slots.size() != active ||
        arrived != active)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");

    const bool packed = first_active->packed;
    const GptOssModelPackage *model = packed ? first_active->model : nullptr;
    for (const auto &slot : slots) {
      if (!slot.active)
        continue;
      if (slot.packed != packed)
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
      if (packed && (!slot.plan || !model || slot.model != model))
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    }
    return ClaimedCohort{claimed_slots, operations,
                         *common_layer, packed,
                         model,         model ? &model->config() : nullptr,
                         &backend,      generation};
  }

  // This phase executes the frozen Float32 cohort without altering its
  // generation or slot membership.
  void execute_float_cohort_locked(const ClaimedCohort &cohort) {
    if (cohort.packed || cohort.runtime != &backend ||
        cohort.slots.size() != cohort.operations.size())
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    if (cohort.operations.size() > 1)
      backend.execute_routed_moe_batch(cohort.operations, cohort.layer);
    else
      backend.execute_routed_moe(cohort.operations.front(), cohort.layer);
  }

  // This phase binds one packed expert projection for every nonempty member
  // row range and submits the exact retained batch to the backend.
  void execute_packed_projection_locked(const ClaimedCohort &cohort,
                                        std::span<Slot *const> cohort_slots,
                                        std::size_t expert, bool down) {
    if (!cohort.packed || !cohort.model || !cohort.geometry ||
        cohort.runtime != &backend || cohort_slots.empty())
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    const auto &config = *cohort.geometry;
    const auto &parameters = cohort.model->layer(cohort.layer).mlp;
    packed_members.clear();
    for (auto *slot : cohort_slots) {
      const auto begin = slot->plan->expert_offsets[expert];
      const auto end = slot->plan->expert_offsets[expert + 1];
      if (begin == end)
        continue;
      // One projection shares one immutable original bias slice. Binding
      // copies retain the first member's validation; another layer/expert/
      // projection starts a new slice, and an unselected expert creates none.
      auto bias = [&] {
        if (!packed_members.empty())
          return ModelExecutionTensorBinding(packed_members.front().bias);
        const auto bias_width =
            down ? config.hidden_width
                 : rendezvous_checked_multiply(
                       config.intermediate_width, std::size_t{2},
                       "GPT-OSS packed bias width overflows");
        const auto bias_offset = rendezvous_checked_multiply(
            expert, bias_width, "GPT-OSS packed bias offset overflows");
        const auto &bias_parameter =
            down ? parameters.down_bias : parameters.gate_up_bias;
        return ModelExecutionTensorBinding::parameter(TensorHandle(
            TensorDesc::f32({static_cast<std::int64_t>(bias_width)}),
            bias_parameter.tensor().storage(),
            rendezvous_checked_add(bias_parameter.tensor().offset_bytes(),
                                   rendezvous_checked_multiply(
                                       bias_offset, sizeof(float),
                                       "GPT-OSS packed bias offset overflows"),
                                   "GPT-OSS packed bias offset overflows"),
            rendezvous_checked_multiply(bias_width, sizeof(float),
                                        "GPT-OSS packed bias bytes overflow")));
      }();
      const auto &workspace = slot->plan->routed->workspace();
      packed_members.push_back({slot->operation, begin,
                                std::span<const VulkanExpertSelectedRow>(
                                    slot->row_map.data() + begin, end - begin),
                                ModelExecutionTensorBinding::input(
                                    down ? workspace.gated_product.tensor()
                                         : workspace.weighted_output.tensor()),
                                std::move(bias),
                                ModelExecutionTensorBinding::output(
                                    down ? workspace.expert_output.tensor()
                                         : workspace.gate_up.tensor())});
    }
    if (!packed_members.empty())
      backend.execute_packed_expert_projection_batch(
          packed_members, cohort.layer, expert, down);
  }

  // This phase preserves gate/up, activation, then down ordering for every
  // expert in the frozen packed cohort.
  void execute_packed_cohort_locked(const ClaimedCohort &cohort) {
    if (!cohort.packed || !cohort.model || !cohort.geometry)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    const auto &config = *cohort.geometry;
    for (auto &group : packed_job_slots)
      group.clear();
    for (auto *slot : cohort.slots) {
      validate_serving_job_kind(slot->operation.job_kind);
      const auto group =
          slot->operation.job_kind == ServingJobKind::PrefillChunk
              ? std::size_t{0}
              : std::size_t{1};
      packed_job_slots[group].push_back(slot);
    }
    for (const auto &group : packed_job_slots) {
      if (group.empty())
        continue;
      for (std::size_t expert = 0; expert < config.expert_count; ++expert) {
        execute_packed_projection_locked(cohort, group, expert, false);
        if (!packed_members.empty()) {
          for (auto *slot : group) {
            const auto begin = slot->plan->expert_offsets[expert];
            const auto end = slot->plan->expert_offsets[expert + 1];
            if (begin != end)
              activate_expert_range(*slot->plan, begin, end);
          }
        }
        execute_packed_projection_locked(cohort, group, expert, true);
      }
    }
  }

  // Completes the frozen members' ordered host merges before their H2Ds share
  // one fence. Residual/predecessor publication remains member-local; no new
  // cohort formation wait is introduced by this already claimed generation.
  void merge_and_upload_packed_cohort_locked(const ClaimedCohort &cohort) {
    if (!cohort.packed)
      process_fatal_invariant("GPT-OSS packed output cohort");
    packed_output_members.clear();
    for (auto *slot : cohort.slots) {
      scatter_weight_and_merge_experts(*slot->plan);
      packed_output_members.push_back(
          {slot->operation, ModelExecutionTensorBinding::input(
                                slot->plan->routed->output().tensor())});
    }
    backend.upload_packed_routed_output_batch(packed_output_members,
                                             cohort.layer);
  }

  // This phase clears only the claimed generation and publishes one wakeup
  // after every active member has completed backend execution.
  void settle_generation_locked(const ClaimedCohort &cohort) noexcept {
    if (cohort.generation != generation || cohort.slots.size() != active ||
        cohort.operations.size() != active || arrived != active)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    for (auto *slot : cohort.slots) {
      if (!slot->active || !slot->arrived)
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
      slot->arrived = false;
      slot->packed = false;
      slot->plan = nullptr;
      slot->row_map = {};
      slot->model = nullptr;
    }
    arrived = 0;
    ++generation;
    cv.notify_all();
  }

  // This monitor-held parent advances one claimed cohort through execution,
  // optional packed merge/upload, and exact-generation settlement.
  void process_locked() noexcept {
    try {
      const auto cohort = claim_compatible_cohort_locked();
      if (cohort.packed) {
        execute_packed_cohort_locked(cohort);
        merge_and_upload_packed_cohort_locked(cohort);
      } else {
        execute_float_cohort_locked(cohort);
      }
      settle_generation_locked(cohort);
    } catch (...) {
      process_fatal_invariant("GPT-OSS expert cohort execution");
    }
  }

  void arrive_float(std::size_t participant, std::uint64_t membership_identity,
                    ServingOperation operation, std::size_t layer) noexcept {
    std::unique_lock lock(mutex);
    if (membership_identity != identity || participant >= slots.size() ||
        !slots[participant].active || slots[participant].arrived)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    const auto observed = generation;
    auto &slot = slots[participant];
    slot.arrived = true;
    slot.packed = false;
    slot.operation = operation;
    slot.layer = layer;
    ++arrived;
    if (arrived == active)
      process_locked();
    else {
      const auto ready = [&] { return generation != observed; };
      CpuAsyncExecutionRuntime::blocking_wait_current(
          ready, [&] { cv.wait(lock, ready); });
    }
  }

  void arrive_packed(std::size_t participant, std::uint64_t membership_identity,
                     ServingOperation operation, std::size_t layer,
                     LayerPlan &plan,
                     std::span<const VulkanExpertSelectedRow> row_map,
                     const GptOssModelPackage &model) noexcept {
    std::unique_lock lock(mutex);
    if (membership_identity != identity || participant >= slots.size() ||
        !slots[participant].active || slots[participant].arrived)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    const auto observed = generation;
    auto &slot = slots[participant];
    slot.arrived = true;
    slot.packed = true;
    slot.operation = operation;
    slot.layer = layer;
    slot.plan = &plan;
    slot.row_map = row_map;
    slot.model = &model;
    ++arrived;
    if (arrived == active)
      process_locked();
    else {
      const auto ready = [&] { return generation != observed; };
      CpuAsyncExecutionRuntime::blocking_wait_current(
          ready, [&] { cv.wait(lock, ready); });
    }
  }

  void drop(std::size_t participant,
            std::uint64_t membership_identity) noexcept {
    std::unique_lock lock(mutex);
    if (membership_identity != identity || participant >= slots.size() ||
        !slots[participant].active || slots[participant].arrived || !active)
      ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
    slots[participant].active = false;
    --active;
    if (active && arrived == active)
      process_locked();
    else if (!active) {
      if (arrived)
        ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
      ++generation;
      cv.notify_all();
    }
  }

  TransformerVulkanBackend &backend;
  std::vector<Slot> slots;
  std::vector<Slot *> claimed_slots;
  std::vector<ServingOperation> operations;
  std::vector<TransformerVulkanPackedExpertBatchMember> packed_members;
  std::vector<TransformerVulkanPackedOutputBatchMember> packed_output_members;
  std::array<std::vector<Slot *>, 2> packed_job_slots;
  std::size_t active = 0;
  std::size_t arrived = 0;
  std::uint64_t generation = 0;
  std::uint64_t identity = 0;
  std::mutex mutex;
  std::condition_variable cv;
};

GptOssVulkanExpertBatchCoordinator::GptOssVulkanExpertBatchCoordinator(
    TransformerVulkanBackend &backend, std::size_t participants)
    : impl_(std::make_unique<Impl>(backend, participants)) {
  reset(participants);
}
GptOssVulkanExpertBatchCoordinator::~GptOssVulkanExpertBatchCoordinator() =
    default;

void GptOssVulkanExpertBatchCoordinator::reset(std::size_t participants) {
  impl_->reset(participants);
}

void GptOssVulkanExpertBatchCoordinator::drop_participant(
    std::size_t participant, std::uint64_t identity) noexcept {
  impl_->drop(participant, identity);
}

std::uint64_t
GptOssVulkanExpertBatchCoordinator::membership_identity() const noexcept {
  return impl_->identity;
}

void GptOssVulkanExpertBatchCoordinator::arrive_packed(
    std::size_t participant, std::uint64_t identity,
    const ServingOperation &operation, std::size_t layer,
    gpt_oss_detail::LayerPlan &plan,
    std::span<const VulkanExpertSelectedRow> row_map,
    const GptOssModelPackage &model) noexcept {
  impl_->arrive_packed(participant, identity, operation, layer, plan, row_map,
                       model);
}

void GptOssVulkanExpertBatchCoordinator::arrive_float(
    std::size_t participant, std::uint64_t identity,
    const ServingOperation &operation, std::size_t layer) noexcept {
  impl_->arrive_float(participant, identity, operation, layer);
}
#endif

class GptOssPhysicalPreparedBarrier {
public:
  explicit GptOssPhysicalPreparedBarrier(std::size_t participants)
      : barrier_(participants) {}

  void arrive_and_wait() noexcept {
    barrier_.count_down();
    CpuAsyncExecutionRuntime::blocking_wait_current(
        [&] { return barrier_.try_wait(); }, [&] { barrier_.wait(); });
  }

private:
  std::latch barrier_;
};

GptOssPhysicalBatchParticipation::GptOssPhysicalBatchParticipation(
    GptOssPhysicalBatchCoordinator *cpu, std::size_t participant,
    GptOssPhysicalPreparedBarrier *barrier
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    GptOssVulkanExpertBatchCoordinator *vulkan
#endif
    ) noexcept
    : cpu_(cpu), participant_(participant), barrier_(barrier)
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_(vulkan)
#endif
{
}

GptOssPhysicalExecutionMembership::~GptOssPhysicalExecutionMembership() {
  if (cpu_)
    cpu_->drop_participant(participant_, cpu_identity_);
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_)
    vulkan_->drop_participant(participant_, vulkan_identity_);
#endif
}

GptOssPhysicalBatchParticipation::~GptOssPhysicalBatchParticipation() {
  if (!membership_available_ || !cpu_)
    return;
  if (barrier_ && !prepared_synchronized_)
    barrier_->arrive_and_wait();
  cpu_->drop_participant(participant_, cpu_->membership_identity());
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_)
    vulkan_->drop_participant(participant_, vulkan_->membership_identity());
#endif
}

PhysicalGemmCandidateLimits GptOssPhysicalBatchParticipation::candidate_limits(
    PhysicalGemmCandidateLimits single_request) const noexcept {
  return cpu_ ? cpu_->candidate_limits() : single_request;
}

void GptOssPhysicalBatchParticipation::synchronize_prepared() noexcept {
  if (!membership_available_)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  if (barrier_ && !prepared_synchronized_) {
    barrier_->arrive_and_wait();
    prepared_synchronized_ = true;
  }
}

GptOssPhysicalExecutionMembership
GptOssPhysicalBatchParticipation::take_membership() noexcept {
  if (!membership_available_)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  if (barrier_ && !prepared_synchronized_)
    ::vulformer::process_fatal_invariant("gpt oss physical rendezvous invariant");
  membership_available_ = false;
  auto *cpu = std::exchange(cpu_, nullptr);
#ifdef VULFORMER_ENABLE_VULKAN
  auto *vulkan = std::exchange(vulkan_, nullptr);
#endif
  GptOssPhysicalExecutionMembership membership{cpu, participant_
#ifdef VULFORMER_ENABLE_VULKAN
                                               ,
                                               vulkan
#endif
  };
  if (cpu)
    membership.cpu_identity_ = cpu->membership_identity();
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan)
    membership.vulkan_identity_ = vulkan->membership_identity();
#endif
  return membership;
}

class GptOssPhysicalBatchLaunchStorage::Impl {
public:
  Impl(std::size_t maximum_participants
#ifdef VULFORMER_ENABLE_VULKAN
       ,
       TransformerVulkanBackend *selected_vulkan_backend
#endif
       )
      : maximum_participants(maximum_participants), cpu(maximum_participants)
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        vulkan_backend(selected_vulkan_backend)
#endif
  {
    if (!maximum_participants)
      throw std::invalid_argument("invalid GPT-OSS launch capacity");
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend)
      vulkan = std::make_unique<GptOssVulkanExpertBatchCoordinator>(
          *vulkan_backend, maximum_participants);
#endif
  }

  std::size_t maximum_participants;
  GptOssPhysicalBatchCoordinator cpu;
#ifdef VULFORMER_ENABLE_VULKAN
  TransformerVulkanBackend *vulkan_backend = nullptr;
  std::unique_ptr<GptOssVulkanExpertBatchCoordinator> vulkan;
#endif
  std::atomic_flag running = ATOMIC_FLAG_INIT;
};

GptOssPhysicalBatchLaunchStorage::GptOssPhysicalBatchLaunchStorage(
    std::size_t maximum_participants
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    TransformerVulkanBackend *vulkan_backend
#endif
    )
    : impl_(std::make_unique<Impl>(maximum_participants
#ifdef VULFORMER_ENABLE_VULKAN
                                   ,
                                   vulkan_backend
#endif
                                   )) {
}

GptOssPhysicalBatchLaunchStorage::~GptOssPhysicalBatchLaunchStorage() = default;

// A generation borrows prepared members until the exact final Runnable
// retires. The parent holds this stack authority through its M17-declared
// completion predicate wait; no participant or coordinator outlives it.
class GptOssPhysicalRunnableGeneration {
public:
  GptOssPhysicalRunnableGeneration(
      std::span<GptOssPhysicalBatchParticipant *> participants,
      GptOssPhysicalBatchCoordinator &cpu,
      const GptOssPhysicalBatchLaunchTestHook &launch_test_hook
#ifdef VULFORMER_ENABLE_VULKAN
      , GptOssVulkanExpertBatchCoordinator *vulkan
#endif
      )
      : participants_(participants), cpu_(cpu), prepared_(participants.size()),
        remaining_(participants.size()), launch_test_hook_(launch_test_hook)
#ifdef VULFORMER_ENABLE_VULKAN
        , vulkan_(vulkan)
#endif
  {}

  void execute(std::size_t index) noexcept {
    if (index >= participants_.size())
      process_fatal_invariant("GPT-OSS participant Runnable index");
    try {
      participants_[index]->execute(GptOssPhysicalBatchParticipation{
          &cpu_, index, &prepared_
#ifdef VULFORMER_ENABLE_VULKAN
          , vulkan_
#endif
      });
    } catch (...) {
      process_fatal_invariant("GPT-OSS admitted participant Runnable");
    }
  }

  // Keep the completion gate through the final notification. The parent
  // cannot reclaim the generation until every callback has left this gate.
  void complete_one() noexcept {
    std::lock_guard lock(completion_mutex_);
    if (remaining_ == 0)
      process_fatal_invariant("GPT-OSS participant completion accounting");
    --remaining_;
    if (remaining_ == 0) {
      try {
        if (launch_test_hook_.after_final_completion_publication)
          launch_test_hook_.after_final_completion_publication(completion_mutex_);
      } catch (...) {
        process_fatal_invariant("GPT-OSS completion test hook");
      }
      completion_cv_.notify_all();
    }
  }

  void wait_complete() noexcept {
    CpuAsyncExecutionRuntime::blocking_wait_current(
        [&] {
          std::lock_guard lock(completion_mutex_);
          return remaining_ == 0;
        },
        [&] {
          std::unique_lock lock(completion_mutex_);
          completion_cv_.wait(lock, [&] { return remaining_ == 0; });
        });
  }

private:
  std::span<GptOssPhysicalBatchParticipant *> participants_;
  GptOssPhysicalBatchCoordinator &cpu_;
  GptOssPhysicalPreparedBarrier prepared_;
  std::mutex completion_mutex_;
  std::condition_variable completion_cv_;
  std::size_t remaining_;
  const GptOssPhysicalBatchLaunchTestHook &launch_test_hook_;
#ifdef VULFORMER_ENABLE_VULKAN
  GptOssVulkanExpertBatchCoordinator *vulkan_ = nullptr;
#endif
};

// Execute one borrowed generation member; the upper lease owner must retire
// its claim before publishing completion for this member.
void execute_gpt_oss_physical_participant(
    GptOssPhysicalParticipantRunnable claim) noexcept {
  if (!claim.generation)
    process_fatal_invariant("GPT-OSS null participant generation");
  auto *generation =
      static_cast<GptOssPhysicalRunnableGeneration *>(claim.generation);
  generation->execute(claim.participant);
}

// Release the parent's generation wait only after the upper claim is retired.
void complete_gpt_oss_physical_participant(
    GptOssPhysicalParticipantRunnable claim) noexcept {
  if (!claim.generation)
    process_fatal_invariant("GPT-OSS null participant completion generation");
  auto *generation =
      static_cast<GptOssPhysicalRunnableGeneration *>(claim.generation);
  generation->complete_one();
}

GptOssPhysicalBatchCoordinatorSnapshot run_prepared_gpt_oss_physical_batch(
    GptOssPhysicalBatchLaunchStorage &launch_storage,
    GptOssPhysicalParticipantPublisher publisher,
    PhysicalGemmReadyBuckets &ready, CpuPhysicalBatcher &batcher,
    std::size_t maximum_packed_rows,
    std::span<GptOssPhysicalBatchParticipant *> participants
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    TransformerVulkanBackend *vulkan_backend
#endif
    ,
    const std::function<void()> &before_participant_launch,
    const GptOssPhysicalBatchLaunchTestHook &launch_test_hook) {
  if (participants.empty())
    return {};
  if (!publisher.context || !publisher.publish_authorized)
    throw std::invalid_argument("GPT-OSS physical participant publisher is null");
  for (const auto *participant : participants)
    if (!participant)
      throw std::invalid_argument("GPT-OSS physical participant is null");
  auto &storage = *launch_storage.impl_;
  if (participants.size() > storage.maximum_participants ||
      storage.running.test_and_set(std::memory_order_acq_rel))
    throw std::invalid_argument("GPT-OSS physical launch exceeds capacity");
  try {
    storage.cpu.reset(ready, batcher, participants.size(), maximum_packed_rows);
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend != storage.vulkan_backend ||
        static_cast<bool>(vulkan_backend) != static_cast<bool>(storage.vulkan))
      throw std::invalid_argument("GPT-OSS Vulkan launch owner mismatch");
    if (storage.vulkan)
      storage.vulkan->reset(participants.size());
#endif
    // Complete every throwing preflight before the first Runnable is visible.
    if (before_participant_launch)
      before_participant_launch();
    for (std::size_t index = 0; index < participants.size(); ++index)
      if (launch_test_hook.before_participant_publication)
        launch_test_hook.before_participant_publication(index);
  } catch (...) {
    storage.running.clear(std::memory_order_release);
    throw;
  }
  GptOssPhysicalRunnableGeneration generation{
      participants, storage.cpu, launch_test_hook
#ifdef VULFORMER_ENABLE_VULKAN
      , storage.vulkan.get()
#endif
  };
  for (std::size_t index = 0; index < participants.size(); ++index)
    publisher.publish_authorized(publisher.context, {&generation, index});
  generation.wait_complete();
  const auto snapshot = storage.cpu.snapshot();
  storage.running.clear(std::memory_order_release);
  return snapshot;
}

} // namespace vulformer
