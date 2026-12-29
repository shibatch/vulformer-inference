#pragma once

#include "execution/physical_operation/physical_gemm_operation.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vulformer {

enum class VulkanExpertRepresentation {
  Float32,
  Bf16,
  Mxfp4,
  PackedGguf,
  RetainedScalar,
};

enum class VulkanExpertProjection {
  Gate,
  Up,
  CombinedGateUp,
  Down,
};

struct VulkanExpertBatchCapacity {
  std::size_t members = 0;
  std::size_t selected_rows = 0;
  std::size_t row_map_entries = 0;
  std::size_t ready_groups = 0;
  std::size_t operations = 0;
  std::size_t completion_routes = 0;

  void validate() const;
};

struct VulkanExpertBatchCompatibility {
  PhysicalGemmCompatibilityKey physical;
  std::uint64_t runtime_identity = 0;
  std::uint64_t physical_device_identity = 0;
  std::uint64_t logical_device_identity = 0;
  VulkanExpertRepresentation representation =
      VulkanExpertRepresentation::Float32;
  VulkanExpertProjection projection = VulkanExpertProjection::Gate;
  std::size_t logical_expert = 0;
  std::size_t physical_expert = 0;
  std::uint64_t expert_mapping_revision = 0;
  std::uint64_t weight_generation = 0;
  std::uint64_t auxiliary_weight_generation = 0;
  std::uint64_t activation_semantic = 0;
  std::uint64_t contribution_semantic = 0;
  std::uint64_t complete_m_revision = 0;

  void validate() const;
  bool operator==(const VulkanExpertBatchCompatibility &) const noexcept =
      default;
};

struct VulkanExpertSelectedRow {
  std::size_t logical_row = 0;
  std::size_t selected_slot = 0;
  std::size_t logical_expert = 0;
  std::size_t physical_expert = 0;
  std::size_t output_row = 0;
};

struct VulkanExpertBatchCandidate {
  ServingOperation operation;
  VulkanExpertBatchCompatibility compatibility;
  std::span<const VulkanExpertSelectedRow> rows;
};

struct VulkanExpertBatchMember {
  ServingOperation operation;
  std::size_t source_candidate = 0;
  std::size_t packed_row_begin = 0;
  std::size_t packed_row_end = 0;
};

struct VulkanExpertBatchRowMap {
  ModelExecutionRequestId request;
  std::uint64_t request_epoch = 0;
  ModelExecutionUnitIdentity unit;
  ServingOperationId operation;
  std::size_t packed_row = 0;
  std::size_t logical_row = 0;
  std::size_t selected_slot = 0;
  std::size_t logical_expert = 0;
  std::size_t physical_expert = 0;
  std::size_t output_row = 0;
};

struct VulkanExpertPreparedBatch {
  VulkanExpertBatchCompatibility compatibility;
  std::span<const VulkanExpertBatchMember> members;
  std::span<const VulkanExpertBatchRowMap> rows;
};

void validate_vulkan_expert_batch_execution_binding(
    const VulkanExpertPreparedBatch &prepared,
    std::span<const VulkanExpertBatchCandidate> candidates,
    std::span<const std::size_t> output_row_begins);

struct VulkanExpertBatchSnapshot {
  VulkanExpertBatchCapacity capacity;
  std::uint64_t prepared_groups = 0;
  std::uint64_t admitted_groups = 0;
  std::uint64_t completed_groups = 0;
  std::uint64_t physical_members = 0;
  std::uint64_t physical_rows = 0;
  std::uint64_t multi_request_groups = 0;
  std::uint64_t float32_groups = 0;
  std::uint64_t mxfp4_groups = 0;
  std::uint64_t mxfp4_chunks = 0;
  std::uint64_t packed_gguf_groups = 0;
  std::uint64_t packed_gguf_chunks = 0;
  std::size_t maximum_members = 0;
  std::size_t maximum_rows = 0;
  bool prepared = false;
  bool admitted = false;
};

// A bounded, allocation-free-after-construction row-map and claim owner.  It
// does not schedule work or submit Vulkan commands; the existing serving
// scheduler, M19.1 selector, and Q4.3 operation authorities retain those
// responsibilities.
class VulkanExpertBatchPlanner {
public:
  explicit VulkanExpertBatchPlanner(VulkanExpertBatchCapacity capacity);
  VulkanExpertBatchPlanner(const VulkanExpertBatchPlanner &) = delete;
  VulkanExpertBatchPlanner &operator=(const VulkanExpertBatchPlanner &) =
      delete;

  VulkanExpertPreparedBatch
  prepare(std::span<const VulkanExpertBatchCandidate> candidates);
  void admit() noexcept;
  void complete(std::size_t physical_chunks) noexcept;
  void cancel_before_admission() noexcept;
  VulkanExpertBatchSnapshot snapshot() const noexcept;

private:
  VulkanExpertBatchCapacity capacity_;
  std::vector<std::size_t> order_;
  std::vector<VulkanExpertBatchMember> members_;
  std::vector<VulkanExpertBatchRowMap> rows_;
  VulkanExpertBatchCompatibility compatibility_;
  VulkanExpertBatchSnapshot snapshot_;
};

} // namespace vulformer
