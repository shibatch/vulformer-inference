#pragma once

#include <cstdint>
#include <limits>

namespace vulformer {

// Identifies the kind of work bracketed by one Vulkan device timestamp pair.
enum class VulkanDeviceOperationKind : std::uint8_t {
  ComputeDispatch,
  HostToDeviceCopy,
  DeviceToHostCopy,
  DeviceToDeviceCopy,
};

// Identifies the Transformer phase responsible for one timed Vulkan
// operation. This is diagnostic attribution only: it must never participate
// in admission, dispatch selection, or execution ownership.
enum class VulkanTransformerStage : std::uint8_t {
  Unattributed,
  RmsNorm,
  QkvProjection,
  RopeKvPublication,
  FusedAttention,
  OutputProjection,
  Residual,
  Ffn,
  FinalLogits,
  Sampling,
};

constexpr const char *
vulkan_transformer_stage_name(VulkanTransformerStage stage) noexcept {
  switch (stage) {
  case VulkanTransformerStage::Unattributed:
    return "unattributed";
  case VulkanTransformerStage::RmsNorm:
    return "rmsnorm";
  case VulkanTransformerStage::QkvProjection:
    return "qkv_projection";
  case VulkanTransformerStage::RopeKvPublication:
    return "rope_kv_publication";
  case VulkanTransformerStage::FusedAttention:
    return "fused_attention";
  case VulkanTransformerStage::OutputProjection:
    return "output_projection";
  case VulkanTransformerStage::Residual:
    return "residual";
  case VulkanTransformerStage::Ffn:
    return "ffn";
  case VulkanTransformerStage::FinalLogits:
    return "final_logits";
  case VulkanTransformerStage::Sampling:
    return "sampling";
  }
  return "invalid";
}

// Derives a stable diagnostic identity for the pack or scatter copies around
// one known compute kernel; zero denotes an unrepresentable kernel identity.
constexpr std::uint32_t
vulkan_packed_member_copy_operation_id(std::uint32_t kernel_id,
                                       bool output_scatter) noexcept {
  if (kernel_id == 0 ||
      kernel_id > (std::numeric_limits<std::uint32_t>::max() - 2) / 2)
    return 0;
  return kernel_id * 2 + (output_scatter ? 2 : 1);
}

// Folds one ordered physical copy region into a diagnostic fingerprint. This
// is a correlation aid, never validation or ownership authority.
constexpr std::uint64_t vulkan_transfer_range_fingerprint(
    std::uint64_t current, std::uint64_t source_storage,
    std::uint64_t source_offset, std::uint64_t destination_storage,
    std::uint64_t destination_offset, std::uint64_t bytes) noexcept {
  auto value = current ? current : UINT64_C(14695981039346656037);
  const auto fold = [&](std::uint64_t field) {
    for (unsigned byte = 0; byte != 8; ++byte) {
      value ^= (field >> (byte * 8)) & UINT64_C(0xff);
      value *= UINT64_C(1099511628211);
    }
  };
  fold(source_storage);
  fold(source_offset);
  fold(destination_storage);
  fold(destination_offset);
  fold(bytes);
  return value;
}

struct VulkanDeviceOperationIdentity {
  VulkanDeviceOperationKind kind = VulkanDeviceOperationKind::ComputeDispatch;
  std::uint32_t stable_id = 0;
  std::uint32_t revision = 0;

  bool operator==(const VulkanDeviceOperationIdentity &) const = default;
};

// Optional logical work attached to one timed compute dispatch. Zero fields
// mean that useful work is not derivable at this boundary.
struct VulkanDeviceWorkload {
  std::uint64_t rows = 0;
  std::uint64_t k = 0;
  std::uint64_t n = 0;
  std::uint64_t input_bytes = 0;
  std::uint64_t weight_bytes = 0;
  std::uint64_t output_bytes = 0;
  std::uint64_t useful_arithmetic_operations = 0;

  bool operator==(const VulkanDeviceWorkload &) const = default;
};

// Retains diagnostic attribution that must not become a dispatch, admission,
// or fixed aggregate-capacity key. The owning operation derives every field
// from its already validated physical inputs before publication.
struct VulkanDeviceOperationDetail {
  VulkanDeviceWorkload workload;
  // Nonzero only when the operation owner can derive exact GEMM arithmetic.
  // Keeping the two counts separate avoids assuming fused execution.
  std::uint64_t logical_multiplications = 0;
  std::uint64_t logical_accumulation_additions = 0;
  std::uint64_t resource_identity = 0;
  std::uint64_t execution_unit = 0;
  std::uint32_t semantic_role = 0;
  std::uint64_t cohort_members = 0;
  // Copy fields describe the physical timed batch. A range-set identity is
  // zero only when this boundary cannot derive the complete ordered regions.
  std::uint64_t copy_regions = 0;
  std::uint64_t transfer_bytes = 0;
  std::uint64_t transfer_range_fingerprint = 0;
  std::uint64_t first_source_storage_identity = 0;
  std::uint64_t first_source_offset_bytes = 0;
  std::uint64_t first_destination_storage_identity = 0;
  std::uint64_t first_destination_offset_bytes = 0;
  // Counts belong to the actual submitted command stream represented by this
  // timed compute operation, including a selected replay or replacement.
  std::uint32_t producer_to_gather_barriers = 0;
  std::uint32_t producer_to_compute_barriers = 0;
  std::uint32_t compute_to_transfer_barriers = 0;
  // 255 means this operation has no quantized activation binding. These
  // diagnostic fields distinguish compiled representation and tuning outcome
  // without changing the canonical kernel identity or dispatch authority.
  std::uint8_t activation_input_implementation = 255;
  std::uint8_t activation_output_implementation = 255;
  std::uint8_t computation_mode = 255;
  std::uint8_t tuning_decision = 0;
  std::uint8_t tuning_candidate_count = 0;
  std::uint8_t tuning_probe = 0;
  VulkanTransformerStage transformer_stage =
      VulkanTransformerStage::Unattributed;

  bool operator==(const VulkanDeviceOperationDetail &) const = default;
};

} // namespace vulformer
