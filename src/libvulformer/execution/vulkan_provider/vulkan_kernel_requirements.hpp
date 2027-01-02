#pragma once

#include "execution/physical_operation/vulkan_compute_profile.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/vulkan_provider/quantized_vulkan_physical_layout.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace vulformer {

enum class VulkanKernelOperationFamily : std::uint8_t {
  QuantizedProjection,
};

enum class VulkanSubgroupRequirement : std::uint8_t {
  None,
};

enum class VulkanKernelRequiredFeature : std::uint32_t {
  ShaderInt32 = 1u << 0,
  ShaderFloat32 = 1u << 1,
  ShaderIntegerDotProduct = 1u << 2,
  CooperativeMatrixInt8_16x64x32 = 1u << 3,
  PackedPrefillMatrix = 1u << 4,
};

inline constexpr std::uint32_t kInt16MatrixTileRows = 16;
inline constexpr std::uint32_t kInt16MatrixTileColumns = 64;
inline constexpr std::uint32_t kInt16MatrixTileDepth = 32;
inline constexpr std::uint32_t kInt16MatrixTileLocalSize = 32;
inline constexpr std::uint32_t kInt16MatrixTileLocalSize64 = 64;
inline constexpr std::uint32_t kInt16MatrixTileSharedBytes =
    (2 * kInt16MatrixTileRows + kInt16MatrixTileColumns) *
        kInt16MatrixTileDepth * sizeof(std::int8_t) +
    kInt16MatrixTileRows * (sizeof(float) + sizeof(std::int32_t)) +
    kInt16MatrixTileColumns * 2 * sizeof(float);
inline constexpr std::uint32_t kQ6KInt16MatrixTileSharedBytes =
    kInt16MatrixTileSharedBytes +
    kInt16MatrixTileColumns * kInt16MatrixTileDepth * sizeof(std::int8_t) -
    kInt16MatrixTileRows * sizeof(std::int32_t);

// Matrix geometry of paged_attention_compiled_prefill_matrix_fp32.comp.
inline constexpr std::uint32_t kPrefillAttentionMatrixRows = 64;
inline constexpr std::uint32_t kPrefillAttentionMatrixTokens = 32;
inline constexpr std::uint32_t kPrefillAttentionMatrixDimensions = 128;
inline constexpr std::uint32_t kPrefillAttentionMatrixLanes = 128;

struct PackedPrefillMatrixShape {
  std::uint32_t rows, columns, depth;
  std::uint32_t shared_bytes;
};

// Matrix A holds weight columns, so the Vulkan matrix M and N axes are
// the projection's columns and rows respectively.
inline constexpr PackedPrefillMatrixShape kQ4KPrefillMatrix128{
    128, 128, 32, 32 * 1024};
inline constexpr PackedPrefillMatrixShape kQ6KPrefillMatrix128{
    128, 64, 64, 36 * 1024};
inline constexpr PackedPrefillMatrixShape kPackedPrefillMatrix256{
    256, 128, 32, 44 * 1024};

inline constexpr std::uint32_t kInt16RegisterTileRows = 32;
inline constexpr std::uint32_t kInt16RegisterTileColumns = 64;
inline constexpr std::uint32_t kInt16RegisterTileLanes = 128;
inline constexpr std::uint32_t kInt16RegisterTileKBlocks = 4;
inline constexpr std::uint32_t kInt16RegisterTileSharedBytes =
    kInt16RegisterTileKBlocks *
    (kInt16RegisterTileRows * (4 * 4 + 4) * sizeof(std::int32_t) +
     kInt16RegisterTileColumns * (3 + 8) * sizeof(std::int32_t));
inline constexpr std::uint32_t kInt16RegisterTile64Rows = 64;
inline constexpr std::uint32_t kInt16RegisterTile64SharedBytes =
    // Two blocks per K window, with up to 12 words per decoded K-block.
    2 * (kInt16RegisterTile64Rows * 20 + kInt16RegisterTileColumns * 12) *
    sizeof(std::uint32_t);
// Align the converted block's scale and sum to the four-word vectors.
inline constexpr std::uint32_t kInt16RegisterTileMaximumRows =
    std::uint32_t{1} << (std::numeric_limits<std::uint32_t>::digits - 1);

enum class VulkanKernelRequiredExtension : std::uint8_t {
  None,
  ShaderFloatControlsCoreOrExtension,
};

constexpr std::uint8_t
vulkan_kernel_storage_mode_bit(ActivationStorageMode mode) noexcept {
  return static_cast<std::uint8_t>(1u << static_cast<std::uint8_t>(mode));
}

constexpr std::uint8_t
vulkan_kernel_computation_mode_bit(ComputationMode mode) noexcept {
  return static_cast<std::uint8_t>(1u << static_cast<std::uint8_t>(mode));
}

// Declares one canonical kernel family's semantic, storage, numerical,
// capability, resource, and shape requirements; the selection request pins
// the exact compiled module within that family.
struct VulkanKernelRequirement {
  VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
  VulkanKernelOperationFamily operation =
      VulkanKernelOperationFamily::QuantizedProjection;
  std::uint8_t supported_input_storage_modes =
      vulkan_kernel_storage_mode_bit(ActivationStorageMode::Float32);
  std::uint8_t supported_output_storage_modes =
      vulkan_kernel_storage_mode_bit(ActivationStorageMode::Float32);
  std::uint8_t supported_computation_modes =
      vulkan_kernel_computation_mode_bit(ComputationMode::Performance);
  std::array<VulkanFloatControlModuleRequirements, 2>
      float_controls_by_computation_mode{};
  std::uint32_t minimum_api_version = 0;
  std::uint32_t required_feature_bits = 0;
  std::array<VulkanKernelRequiredExtension, 2>
      required_extension_by_computation_mode{
          VulkanKernelRequiredExtension::None,
          VulkanKernelRequiredExtension::None};
  std::uint32_t local_size_x = 0;
  std::uint32_t local_size_y = 1;
  std::uint32_t local_size_z = 1;
  std::uint32_t required_shared_bytes = 0;
  VulkanSubgroupRequirement subgroup = VulkanSubgroupRequirement::None;
  std::uint32_t minimum_rows = 0;
  std::uint32_t maximum_rows = 0;
  std::uint32_t exact_rows = 0;
  std::size_t exact_k = 0;
  std::size_t exact_blocks_per_row = 0;
  std::size_t minimum_n_to_k_ratio = 0;
  bool requires_n_greater_k = false;
  bool requires_integral_packed_k = false;
  bool supports_padded_input_stride = false;
  bool supports_padded_output_stride = false;
  bool supports_bias = false;
  bool supports_partial_n = false;
  bool supports_partial_k = false;
  // Every descriptor offset used by this kernel must be a multiple of this
  // power-of-two byte alignment.
  std::size_t required_descriptor_alignment_bytes = 0;
  std::uint32_t kernel_semantic_revision = 0;
  std::uint32_t candidate_set_revision = 0;
  // The rank is only a no-timing fallback; a measured eligible candidate may
  // override it for the exact operation shape.
  std::uint32_t deterministic_rank = 0;

  bool operator==(const VulkanKernelRequirement &) const = default;
};

struct VulkanKernelSelectionRequest {
  VulkanKernelOperationFamily operation =
      VulkanKernelOperationFamily::QuantizedProjection;
  ActivationStorageMode input_storage = ActivationStorageMode::Float32;
  ActivationStorageMode output_storage = ActivationStorageMode::Float32;
  ComputationMode computation_mode = ComputationMode::Performance;
  std::size_t rows = 0;
  std::size_t k = 0;
  std::size_t n = 0;
  std::size_t blocks_per_row = 0;
  // These are the power-of-two descriptor-offset alignments guaranteed by
  // the selected bindings. A deferred arena binding may retain its allocator
  // guarantee before the exact bank is selected; preparation verifies that
  // the eventual binding satisfies the same or a stronger guarantee.
  std::size_t weight_descriptor_alignment_bytes = 0;
  std::size_t scale_descriptor_alignment_bytes = 0;
  std::size_t input_descriptor_alignment_bytes = 0;
  std::size_t bias_descriptor_alignment_bytes = 0;
  std::size_t output_descriptor_alignment_bytes = 0;
  bool integral_packed_k = false;
  bool padded_input_stride = false;
  bool padded_output_stride = false;
  bool has_bias = false;
  bool partial_n = false;
  bool partial_k = false;

  bool operator==(const VulkanKernelSelectionRequest &) const = default;
};

inline constexpr std::size_t kMaximumVulkanKernelCandidates = 16;

// Retains the normalized operation request, complete canonical candidate set,
// winner, and exact selected-device facts used by later consumers.
class VulkanKernelSelectionAuthority final {
public:
  VulkanKernelSelectionAuthority() noexcept = default;
  explicit operator bool() const noexcept;
  const VulkanKernelRequirement &requirement() const;
  const VulkanKernelSelectionRequest &request() const;
  bool
  validates(const VulkanKernelSelectionRequest &request,
            std::span<const VulkanKernelRequirement> candidates,
            const VulkanComputeCapabilitySnapshot &capability) const noexcept;

private:
  VulkanKernelSelectionAuthority(
      VulkanKernelRequirement requirement, VulkanKernelSelectionRequest request,
      std::array<VulkanKernelId, kMaximumVulkanKernelCandidates> candidates,
      std::size_t candidate_count, std::uint32_t candidate_set_revision,
      VulkanComputeCapabilitySnapshot capability) noexcept;
  VulkanKernelRequirement requirement_;
  VulkanKernelSelectionRequest request_;
  std::array<VulkanKernelId, kMaximumVulkanKernelCandidates> candidates_{};
  std::size_t candidate_count_ = 0;
  std::uint32_t candidate_set_revision_ = 0;
  VulkanComputeCapabilitySnapshot capability_;
  bool valid_ = false;

  friend VulkanKernelSelectionAuthority
  select_vulkan_kernel_requirement(std::span<const VulkanKernelRequirement>,
                                   const VulkanKernelSelectionRequest &,
                                   const VulkanComputeCapabilitySnapshot &,
                                   std::optional<VulkanKernelId>);
};

// Returns the complete canonical Q5_0 production candidate set. Candidate
// order is not selection authority; deterministic_rank owns tie-breaking.
std::span<const VulkanKernelRequirement>
q5_0_vulkan_kernel_requirement_registry() noexcept;

// The Q8ACT1 direct-only candidate is deliberately excluded from the ordinary
// Q5_0 registry until its conversion and scratch are wired into Q8ACT2.
std::span<const VulkanKernelRequirement>
q8act1_vulkan_kernel_requirement_registry() noexcept;

const VulkanKernelRequirement &
packed_prefill_requirement(const PackedPrefillKernel &entry);

// An empty span keeps the bounded row-sliced implementation. Eligibility
// still depends on this operation's bindings, device and conversion storage.
std::span<const VulkanKernelRequirement> packed_prefill_requirements(
    QuantizedVulkanKernelPhysicalFormat format) noexcept;

// Looks up the complete family containing this INT16 or wide matrix consumer.
std::span<const VulkanKernelRequirement>
kvr1_5_vulkan_kernel_requirement_registry(VulkanKernelId kernel);

// Returns the single Q8_0 converted-input candidate under the same selector.
std::span<const VulkanKernelRequirement>
q8ext1_vulkan_kernel_requirement_registry() noexcept;

std::span<const VulkanKernelRequirement>
q8ext2_vulkan_kernel_requirement_registry() noexcept;

std::span<const VulkanKernelRequirement>
q8ext3_vulkan_kernel_requirement_registry() noexcept;

// The Q6_K registry distinguishes its two signed 16-value subblock scales.
std::span<const VulkanKernelRequirement>
q8ext4_vulkan_kernel_requirement_registry() noexcept;

// The Q4_K registry binds its unsigned nibble dot and affine subblock minimum.
std::span<const VulkanKernelRequirement>
q8ext5_vulkan_kernel_requirement_registry() noexcept;

// MXFP4 keeps its separate E2M1 and E8M0 source bindings while sharing the
// existing converted-input conversion and bounded integer-dot mechanism.
std::span<const VulkanKernelRequirement>
q8ext6_vulkan_kernel_requirement_registry() noexcept;

// Q5_K binds the fifth-bit plane to its affine 32-weight subblock dot.
std::span<const VulkanKernelRequirement>
q8ext7b_vulkan_kernel_requirement_registry() noexcept;

std::span<const VulkanKernelRequirement>
q3_k_int8_vulkan_kernel_requirement_registry() noexcept;

// A measured preference may replace the deterministic winner only after the
// same canonical membership and eligibility checks have succeeded.
VulkanKernelSelectionAuthority select_vulkan_kernel_requirement(
    std::span<const VulkanKernelRequirement> candidates,
    const VulkanKernelSelectionRequest &request,
    const VulkanComputeCapabilitySnapshot &capability,
    std::optional<VulkanKernelId> preferred = std::nullopt);

// Applies the same typed eligibility predicate used by registry selection.
// This supports capability inspection without issuing a selection authority.
bool vulkan_kernel_requirement_is_eligible(
    const VulkanKernelRequirement &candidate,
    const VulkanKernelSelectionRequest &request,
    const VulkanComputeCapabilitySnapshot &capability) noexcept;

} // namespace vulformer
