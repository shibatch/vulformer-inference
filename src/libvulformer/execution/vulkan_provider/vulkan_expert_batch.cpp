#include "core/source_location.hpp"
#include "execution/vulkan_provider/vulkan_expert_batch.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace vulformer {
namespace {

[[noreturn]] void expert_batch_invariant_fault(
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("Vulkan expert batch", location);
}

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

auto operation_order(const ServingOperation &operation) noexcept {
  return std::tuple(operation.request.value, operation.request_epoch,
                    operation.unit_identity.unit_index,
                    operation.operation.value);
}

} // namespace

void VulkanExpertBatchCapacity::validate() const {
  if (!members || !selected_rows || !row_map_entries || !ready_groups ||
      !operations || !completion_routes)
    throw std::invalid_argument("invalid Vulkan expert batch capacity");
}

void VulkanExpertBatchCompatibility::validate() const {
  if (!runtime_identity || !physical_device_identity ||
      !logical_device_identity || !expert_mapping_revision ||
      !weight_generation || !activation_semantic || !contribution_semantic ||
      !complete_m_revision ||
      physical.domain != ServingExecutionDomain::Device ||
      physical.backend != GemmBackendKind::Vulkan || !physical.place.is_gpu() ||
      !physical.vulkan_capability || !physical.vulkan_resources ||
      !physical.weight_tensor_identity || !physical.prepared_semantic_identity)
    throw std::invalid_argument("invalid Vulkan expert compatibility");
  if (representation == VulkanExpertRepresentation::Float32 ||
      representation == VulkanExpertRepresentation::Bf16) {
    physical.validate();
    const bool float32 =
        representation == VulkanExpertRepresentation::Float32 &&
        physical.kernel_family == PhysicalGemmKernelFamily::VulkanFloat32 &&
        physical.weight_format == PhysicalGemmWeightFormat::Float32 &&
        physical.weight_dtype == PhysicalGemmDType::Float32;
    const bool bf16 =
        representation == VulkanExpertRepresentation::Bf16 &&
        physical.kernel_family == PhysicalGemmKernelFamily::VulkanBf16 &&
        physical.weight_format == PhysicalGemmWeightFormat::RetainedBf16 &&
        physical.weight_dtype == PhysicalGemmDType::PackedBytes;
    if (!float32 && !bf16)
      throw std::invalid_argument("invalid dense Vulkan expert key");
  } else if (representation == VulkanExpertRepresentation::Mxfp4) {
    // Q4.3 owns packed Vulkan preparation outside PhysicalGemmOperation,
    // whose device-domain validator intentionally accepts Float32 only.  The
    // A4.2 key nevertheless retains the exact Q4 source/resident identities,
    // ranges, generations, bias, device, and complete-M revision here.
    if (!physical.model_package_identity || !physical.execution_unit ||
        physical.domain != ServingExecutionDomain::Device ||
        physical.backend != GemmBackendKind::Vulkan ||
        !physical.place.is_gpu() || !physical.k || !physical.n ||
        !physical.weight_tensor_identity ||
        !physical.auxiliary_weight_tensor_identity || !physical.weight.owner ||
        !physical.weight.size_bytes ||
        physical.weight.storage_identity != physical.weight_tensor_identity ||
        physical.weight.kind != PhysicalStorageKind::Device ||
        !physical.auxiliary_weight || !physical.auxiliary_weight->owner ||
        !physical.auxiliary_weight->size_bytes ||
        physical.auxiliary_weight->storage_identity !=
            physical.auxiliary_weight_tensor_identity ||
        physical.auxiliary_weight->kind != PhysicalStorageKind::Device ||
        physical.weight.place != physical.place ||
        physical.auxiliary_weight->place != physical.place ||
        !physical.prepared_semantic_identity ||
        physical.weight_format != PhysicalGemmWeightFormat::Mxfp4E2m1E8m0 ||
        physical.weight_dtype != PhysicalGemmDType::PackedBytes ||
        !auxiliary_weight_generation)
      throw std::invalid_argument("invalid MXFP4 Vulkan expert key");
  } else if (representation == VulkanExpertRepresentation::PackedGguf ||
             representation == VulkanExpertRepresentation::RetainedScalar) {
    const bool retained_scalar =
        representation == VulkanExpertRepresentation::RetainedScalar;
    const bool valid_scalar =
        (physical.weight_format == PhysicalGemmWeightFormat::Float32 &&
         physical.weight_dtype == PhysicalGemmDType::Float32 &&
         physical.weight_layout == PhysicalGemmDenseLayout::RowMajor &&
         physical.kernel_family == PhysicalGemmKernelFamily::VulkanFloat32) ||
        (physical.weight_format == PhysicalGemmWeightFormat::RetainedBf16 &&
         physical.weight_dtype == PhysicalGemmDType::PackedBytes &&
         physical.weight_layout == PhysicalGemmDenseLayout::PackedRows &&
         physical.kernel_family == PhysicalGemmKernelFamily::VulkanBf16);
    if (!physical.model_package_identity || !physical.execution_unit ||
        !physical.k || !physical.n || !physical.weight.owner ||
        !physical.weight.size_bytes ||
        physical.weight.storage_identity != physical.weight_tensor_identity ||
        physical.weight.kind != PhysicalStorageKind::Device ||
        physical.weight.place != physical.place ||
        !physical.prepared_semantic_identity ||
        (retained_scalar ? !valid_scalar
                         : physical.weight_dtype != PhysicalGemmDType::PackedBytes ||
                               physical.weight_format ==
                                   PhysicalGemmWeightFormat::Mxfp4E2m1E8m0) ||
        physical.auxiliary_weight || physical.auxiliary_weight_tensor_identity ||
        auxiliary_weight_generation)
      throw std::invalid_argument("invalid packed GGUF Vulkan expert key");
  } else {
    throw std::invalid_argument("invalid Vulkan expert representation");
  }
}

VulkanExpertBatchPlanner::VulkanExpertBatchPlanner(
    VulkanExpertBatchCapacity capacity)
    : capacity_(capacity) {
  capacity_.validate();
  order_.reserve(capacity_.members);
  members_.reserve(capacity_.members);
  rows_.reserve(capacity_.row_map_entries);
  snapshot_.capacity = capacity_;
}

VulkanExpertPreparedBatch VulkanExpertBatchPlanner::prepare(
    std::span<const VulkanExpertBatchCandidate> candidates) {
  if (snapshot_.prepared || snapshot_.admitted || candidates.empty() ||
      candidates.size() > capacity_.members ||
      candidates.size() > capacity_.operations ||
      candidates.size() > capacity_.completion_routes)
    throw std::invalid_argument("invalid Vulkan expert batch preparation");
  candidates.front().compatibility.validate();
  compatibility_ = candidates.front().compatibility;
  order_.clear();
  members_.clear();
  rows_.clear();
  try {
    std::size_t selected_rows = 0;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
      const auto &candidate = candidates[index];
      candidate.compatibility.validate();
      if (candidate.compatibility != compatibility_)
        throw std::invalid_argument("incompatible Vulkan expert candidate");
      if (candidate.rows.empty())
        throw std::invalid_argument("empty Vulkan expert candidate row map");
      if (!candidate.operation.request.value)
        throw std::invalid_argument("zero Vulkan expert candidate request");
      if (!candidate.operation.unit_identity.request_id.is_valid())
        throw std::invalid_argument(
            "invalid Vulkan expert candidate unit request");
      if (candidate.operation.request.value !=
          candidate.operation.unit_identity.request_id.raw_id())
        throw std::invalid_argument(
            "mismatched Vulkan expert candidate request identity");
      if (!candidate.operation.operation.value)
        throw std::invalid_argument("zero Vulkan expert candidate operation");
      if (!candidate.operation.request_epoch)
        throw std::invalid_argument("zero Vulkan expert candidate epoch");
      selected_rows = checked_add(selected_rows, candidate.rows.size(),
                                  "Vulkan expert selected rows overflow");
      order_.push_back(index);
    }
    if (selected_rows > capacity_.selected_rows ||
        selected_rows > capacity_.row_map_entries)
      throw std::length_error("Vulkan expert selected-row capacity exceeded");
    std::sort(order_.begin(), order_.end(),
              [&](std::size_t left, std::size_t right) {
                return operation_order(candidates[left].operation) <
                       operation_order(candidates[right].operation);
              });
    for (std::size_t ordered = 1; ordered < order_.size(); ++ordered) {
      const auto &left = candidates[order_[ordered - 1]].operation;
      const auto &right = candidates[order_[ordered]].operation;
      if (operation_order(left) == operation_order(right))
        throw std::invalid_argument("duplicate Vulkan expert candidate");
    }
    std::size_t packed_row = 0;
    for (const auto index : order_) {
      const auto &candidate = candidates[index];
      const auto begin = packed_row;
      std::size_t previous_logical_row = 0;
      std::size_t previous_selected_slot = 0;
      bool first = true;
      for (const auto &row : candidate.rows) {
        if (row.logical_expert != compatibility_.logical_expert ||
            row.physical_expert != compatibility_.physical_expert ||
            (!first &&
             std::tuple(row.logical_row, row.selected_slot) <=
                 std::tuple(previous_logical_row, previous_selected_slot)))
          throw std::invalid_argument("invalid Vulkan expert row mapping");
        rows_.push_back({candidate.operation.unit_identity.request_id,
                         candidate.operation.request_epoch,
                         candidate.operation.unit_identity,
                         candidate.operation.operation, packed_row,
                         row.logical_row, row.selected_slot, row.logical_expert,
                         row.physical_expert, row.output_row});
        previous_logical_row = row.logical_row;
        previous_selected_slot = row.selected_slot;
        first = false;
        ++packed_row;
      }
      members_.push_back({candidate.operation, index, begin, packed_row});
    }
  } catch (...) {
    order_.clear();
    members_.clear();
    rows_.clear();
    compatibility_ = {};
    throw;
  }
  snapshot_.prepared = true;
  ++snapshot_.prepared_groups;
  return {compatibility_, members_, rows_};
}

void validate_vulkan_expert_batch_execution_binding(
    const VulkanExpertPreparedBatch &prepared,
    std::span<const VulkanExpertBatchCandidate> candidates,
    std::span<const std::size_t> output_row_begins) {
  if (prepared.members.size() != candidates.size() ||
      output_row_begins.size() != candidates.size() || prepared.rows.empty())
    throw std::invalid_argument("invalid Vulkan expert execution binding");
  std::size_t expected_packed_row = 0;
  for (std::size_t member_index = 0; member_index < prepared.members.size();
       ++member_index) {
    const auto &member = prepared.members[member_index];
    bool duplicate_source = false;
    for (std::size_t prior = 0; prior < member_index; ++prior)
      duplicate_source |=
          prepared.members[prior].source_candidate == member.source_candidate;
    if (member.source_candidate >= candidates.size() || duplicate_source ||
        member.packed_row_begin != expected_packed_row ||
        member.packed_row_end < member.packed_row_begin)
      throw std::invalid_argument("invalid Vulkan expert member binding");
    const auto &candidate = candidates[member.source_candidate];
    if (member.operation != candidate.operation ||
        member.packed_row_end - member.packed_row_begin !=
            candidate.rows.size())
      throw std::invalid_argument("invalid Vulkan expert member binding");
    for (std::size_t local_row = 0; local_row < candidate.rows.size();
         ++local_row) {
      const auto packed_row = member.packed_row_begin + local_row;
      if (packed_row >= prepared.rows.size())
        throw std::invalid_argument("invalid Vulkan expert packed row");
      const auto &actual = prepared.rows[packed_row];
      const auto &expected = candidate.rows[local_row];
      if (actual.request != candidate.operation.unit_identity.request_id ||
          actual.request_epoch != candidate.operation.request_epoch ||
          actual.unit != candidate.operation.unit_identity ||
          actual.operation != candidate.operation.operation ||
          actual.packed_row != packed_row ||
          actual.logical_row != expected.logical_row ||
          actual.selected_slot != expected.selected_slot ||
          actual.logical_expert != expected.logical_expert ||
          actual.physical_expert != expected.physical_expert ||
          actual.output_row !=
              checked_add(output_row_begins[member.source_candidate], local_row,
                          "Vulkan expert output row binding overflows"))
        throw std::invalid_argument("invalid Vulkan expert row binding");
    }
    expected_packed_row = member.packed_row_end;
  }
  if (expected_packed_row != prepared.rows.size())
    throw std::invalid_argument("invalid Vulkan expert row extent");
}

void VulkanExpertBatchPlanner::admit() noexcept {
  if (!snapshot_.prepared || snapshot_.admitted)
    expert_batch_invariant_fault();
  snapshot_.admitted = true;
  ++snapshot_.admitted_groups;
}

void VulkanExpertBatchPlanner::complete(std::size_t physical_chunks) noexcept {
  if (!snapshot_.prepared || !snapshot_.admitted || !physical_chunks)
    expert_batch_invariant_fault();
  if (compatibility_.representation == VulkanExpertRepresentation::Float32 ||
      compatibility_.representation == VulkanExpertRepresentation::Bf16) {
    if (physical_chunks != 1)
      expert_batch_invariant_fault();
    ++snapshot_.float32_groups;
  } else if (compatibility_.representation ==
             VulkanExpertRepresentation::RetainedScalar) {
    ++snapshot_.float32_groups;
  } else if (compatibility_.representation ==
             VulkanExpertRepresentation::Mxfp4) {
    ++snapshot_.mxfp4_groups;
    snapshot_.mxfp4_chunks += physical_chunks;
  } else {
    ++snapshot_.packed_gguf_groups;
    snapshot_.packed_gguf_chunks += physical_chunks;
  }
  snapshot_.physical_members += members_.size();
  snapshot_.physical_rows += rows_.size();
  snapshot_.maximum_members =
      std::max(snapshot_.maximum_members, members_.size());
  snapshot_.maximum_rows = std::max(snapshot_.maximum_rows, rows_.size());
  record_execution_diagnostic_batch(
      {ExecutionDiagnosticBatchKind::VulkanExpert,
       compatibility_.physical.prepared_semantic_identity, members_.size(),
       rows_.size(), capacity_.members, capacity_.selected_rows});
  if (members_.size() > 1)
    ++snapshot_.multi_request_groups;
  ++snapshot_.completed_groups;
  snapshot_.prepared = false;
  snapshot_.admitted = false;
  order_.clear();
  members_.clear();
  rows_.clear();
  compatibility_ = {};
}

void VulkanExpertBatchPlanner::cancel_before_admission() noexcept {
  if (!snapshot_.prepared || snapshot_.admitted)
    expert_batch_invariant_fault();
  snapshot_.prepared = false;
  order_.clear();
  members_.clear();
  rows_.clear();
  compatibility_ = {};
}

VulkanExpertBatchSnapshot VulkanExpertBatchPlanner::snapshot() const noexcept {
  return snapshot_;
}

} // namespace vulformer
