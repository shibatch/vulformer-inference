#include "execution/vulkan_provider/vulkan_kernel_requirements.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

constexpr std::uint32_t make_api_version(std::uint32_t major,
                                         std::uint32_t minor) noexcept {
  return (major << 22) | (minor << 12);
}

// The inventory includes the row16 INT16 artifact and bucketed floating
// modules; older saved tuning choices must not bypass the current candidates.
constexpr std::uint32_t kQ5_0CandidateSetRevision = 8;
constexpr std::uint32_t kShaderInt32 =
    static_cast<std::uint32_t>(VulkanKernelRequiredFeature::ShaderInt32);
constexpr std::uint32_t kShaderFloat32 =
    static_cast<std::uint32_t>(VulkanKernelRequiredFeature::ShaderFloat32);
constexpr std::uint32_t kShaderIntegerDot = static_cast<std::uint32_t>(
    VulkanKernelRequiredFeature::ShaderIntegerDotProduct);
constexpr std::uint32_t kInt8Matrix = static_cast<std::uint32_t>(
    VulkanKernelRequiredFeature::CooperativeMatrixInt8_16x64x32);
constexpr auto kPackedPrefillMatrix =
    static_cast<std::uint32_t>(VulkanKernelRequiredFeature::PackedPrefillMatrix);
constexpr std::uint32_t kKnownFeatureBits =
    kShaderInt32 | kShaderFloat32 | kShaderIntegerDot | kInt8Matrix |
    kPackedPrefillMatrix;
constexpr std::uint32_t kQ4KInt16CandidateRevision = 7;
constexpr std::uint32_t kQ5KInt16CandidateRevision = 5;
constexpr std::uint32_t kQ6KInt16CandidateRevision = 5;
constexpr std::uint32_t kPackedPrefillCandidateRevision = 5;
constexpr std::uint8_t kFloat32Width =
    vulkan_floating_point_width_bit(VulkanFloatingPointWidth::Float32);
constexpr std::uint8_t kAllActivationStorageModes =
    vulkan_kernel_storage_mode_bit(ActivationStorageMode::Float32) |
    vulkan_kernel_storage_mode_bit(ActivationStorageMode::Float16) |
    vulkan_kernel_storage_mode_bit(ActivationStorageMode::BFloat16);
constexpr std::uint8_t kFloat32ActivationStorage =
    vulkan_kernel_storage_mode_bit(ActivationStorageMode::Float32);
constexpr std::uint8_t kAllComputationModes =
    vulkan_kernel_computation_mode_bit(ComputationMode::Performance) |
    vulkan_kernel_computation_mode_bit(ComputationMode::Correctness);

// Builds one member of the Q5_0 optimized family while keeping its numerical
// variants and shared geometry under the same canonical selector authority.
constexpr VulkanKernelRequirement make_q5_0_requirement(
    VulkanKernelId kernel, std::uint32_t local_size_x,
    std::uint32_t required_shared_bytes, std::uint32_t minimum_rows,
    std::uint32_t maximum_rows, std::uint32_t exact_rows, std::size_t exact_k,
    std::size_t exact_blocks_per_row, std::size_t minimum_n_to_k_ratio,
    bool requires_n_greater_k, std::uint32_t deterministic_rank) {
  VulkanKernelRequirement result;
  result.kernel = kernel;
  result.supported_input_storage_modes = kAllActivationStorageModes;
  result.supported_output_storage_modes = kAllActivationStorageModes;
  result.supported_computation_modes = kAllComputationModes;
  result.float_controls_by_computation_mode = {
      VulkanFloatControlModuleRequirements{kFloat32Width, 0, 0, 0},
      VulkanFloatControlModuleRequirements{kFloat32Width, kFloat32Width,
                                           kFloat32Width, kFloat32Width}};
  result.minimum_api_version = make_api_version(1, 0);
  result.required_feature_bits = kShaderInt32 | kShaderFloat32;
  result.required_extension_by_computation_mode = {
      VulkanKernelRequiredExtension::None,
      VulkanKernelRequiredExtension::ShaderFloatControlsCoreOrExtension};
  result.local_size_x = local_size_x;
  result.required_shared_bytes = required_shared_bytes;
  result.minimum_rows = minimum_rows;
  result.maximum_rows = maximum_rows;
  result.exact_rows = exact_rows;
  result.exact_k = exact_k;
  result.exact_blocks_per_row = exact_blocks_per_row;
  result.minimum_n_to_k_ratio = minimum_n_to_k_ratio;
  result.requires_n_greater_k = requires_n_greater_k;
  result.requires_integral_packed_k = true;
  result.supports_padded_input_stride = true;
  result.supports_padded_output_stride = true;
  result.supports_bias = true;
  result.supports_partial_n = true;
  result.required_descriptor_alignment_bytes = 4;
  result.kernel_semantic_revision = 1;
  result.candidate_set_revision = kQ5_0CandidateSetRevision;
  result.deterministic_rank = deterministic_rank;
  return result;
}

constexpr std::array<VulkanKernelRequirement, 5> kQ5_0Registry{{
    make_q5_0_requirement(
        VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64, 64,
        4 * 64 * sizeof(float), 1, 1, 1, 0, 0, 0, false, 30),
    make_q5_0_requirement(
        VulkanKernelId::QuantizedQ5_0RowTile1OutputTile4BlockKLocal64, 64,
        4 * 64 * sizeof(float), 2, 32, 0, 0, 0, 0, false, 20),
    make_q5_0_requirement(
        VulkanKernelId::QuantizedQ5_0ScalarRowTile6BlockKLocal32, 32,
        6 * 32 * sizeof(float), 16, 32, 0, 0, 0, 0, true, 10),
    make_q5_0_requirement(
        VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal32, 32,
        8 * 32 * sizeof(float), 8, 32, 0, 2560, 80, 4, true, 25),
    make_q5_0_requirement(
        VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal64, 64,
        8 * 64 * sizeof(float), 8, 32, 0, 2560, 80, 4, true, 26),
}};

// Keeps resource eligibility and the fallback rank tied to compiled int8 tiles.
constexpr VulkanKernelRequirement make_int8_requirement(VulkanKernelId kernel,
                                                        std::uint32_t local,
                                                        std::uint32_t rows,
                                                        std::uint32_t rank) {
  auto result =
      make_q5_0_requirement(kernel, local, 2 * rows * local * sizeof(float), 1,
                            32, 0, 0, 0, 0, false, rank);
  result.supported_computation_modes =
      vulkan_kernel_computation_mode_bit(ComputationMode::Performance);
  result.required_feature_bits |= kShaderIntegerDot;
  result.requires_integral_packed_k = false;
  result.supports_partial_k = true;
  result.kernel_semantic_revision =
      kernel == VulkanKernelId::QuantizedQ5_0Int8InputDirect ? 5 : 1;
  result.candidate_set_revision =
      kernel == VulkanKernelId::QuantizedQ3_KInt16InputDirect ||
              kernel == VulkanKernelId::QuantizedQ5_1Int16InputDirect ||
              kernel == VulkanKernelId::QuantizedQ5_KInt16InputDirect ||
              kernel == VulkanKernelId::QuantizedIQ4_NLInt16InputDirect ||
              kernel == VulkanKernelId::QuantizedIQ4_XSInt16InputDirect
          ? 3
          : 2;
  return result;
}

// The large INT16 tile has a fixed 4-block staging window. Simple formats use
// 4,480 bytes; K-format candidates additionally retain one Float32 affine or
// secondary scale for each of the 64 decoded blocks.
constexpr VulkanKernelRequirement
make_int16_cooperative_requirement(VulkanKernelId kernel) {
  auto result = make_int8_requirement(
      kernel, 64, 8, 2);
  result.required_shared_bytes =
      kernel == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16 ||
              kernel == VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16
          ? 4736
          : 4480;
  result.minimum_rows = 8;
  result.candidate_set_revision =
      kernel == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16   ? 7
      : kernel == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16
          ? kQ4KInt16CandidateRevision
      : kernel == VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16
          ? kQ6KInt16CandidateRevision
          : 4;
  return result;
}

// This candidate consumes the original Float32 activation and constructs the
// accepted radix-256 block representation only in workgroup storage. Its
// 8x64 tile uses four K blocks, 64 decoded weight rows, and 256 reduction lanes.
constexpr VulkanKernelRequirement make_int16_q5_direct_input_requirement() {
  auto result = make_int8_requirement(
      VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64, 256, 8,
      3);
  result.supported_input_storage_modes = kFloat32ActivationStorage;
  result.required_shared_bytes = 13440;
  result.minimum_rows = 8;
  result.candidate_set_revision = 7;
  return result;
}

// This candidate consumes the established converted-input bank with the same
// large output tile as the direct-input experiment. It isolates MMQ-style
// weight/input reuse from activation-conversion placement.
constexpr VulkanKernelRequirement make_int16_q5_cooperative64_requirement() {
  auto result = make_int8_requirement(
      VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64, 256, 8, 4);
  result.required_shared_bytes = 11392;
  result.minimum_rows = 8;
  result.candidate_set_revision = 7;
  return result;
}

// Q4_K uses the same 64-column converted-input tile while retaining one
// additional affine-minimum value for every staged weight row.
constexpr VulkanKernelRequirement make_int16_q4_k_cooperative64_requirement() {
  auto result = make_int8_requirement(
      VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64, 256, 8, 3);
  result.required_shared_bytes = 12416;
  result.minimum_rows = 8;
  result.candidate_set_revision = kQ4KInt16CandidateRevision;
  return result;
}

// The c24 completed-shape candidate retains three row groups per lane so one
// weight tile serves the entire physical decode cohort.
constexpr VulkanKernelRequirement make_int16_q5_cooperative_row24_requirement() {
  auto result = make_int8_requirement(
      VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64, 256, 24, 5);
  result.required_shared_bytes = 15744;
  result.minimum_rows = 24;
  result.candidate_set_revision = 7;
  return result;
}

constexpr VulkanKernelRequirement make_int16_q5_direct_requirement() {
  auto result = make_int8_requirement(
      VulkanKernelId::QuantizedQ5_0Int16InputDirect, 32, 8, 1);
  result.candidate_set_revision = 7;
  return result;
}

constexpr VulkanKernelRequirement make_int16_q8_direct_requirement() {
  auto result = make_int8_requirement(
      VulkanKernelId::QuantizedQ8_0Int16InputDirect, 32, 8, 1);
  result.candidate_set_revision = 4;
  return result;
}

constexpr VulkanKernelRequirement
make_int16_k_row4_requirement(VulkanKernelId kernel) {
  constexpr std::uint32_t row_tile = 4;
  // Leave untimed selection on the established row-eight geometry.
  auto result = make_int8_requirement(kernel, 32, row_tile, 5);
  result.minimum_rows = 2;
  result.candidate_set_revision =
      kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow4
          ? kQ4KInt16CandidateRevision
          : kQ5KInt16CandidateRevision;
  return result;
}

constexpr VulkanKernelRequirement
make_int16_k_matrix_requirement(VulkanKernelId kernel) {
  const bool local64 = is_int16_matrix_tile_local64_kernel(kernel);
  const bool q6_k = kernel == VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64;
  auto result = make_int8_requirement(
      kernel, local64 ? kInt16MatrixTileLocalSize64 : kInt16MatrixTileLocalSize,
      kInt16MatrixTileRows, 6);
  result.minimum_api_version = make_api_version(1, 3);
  result.minimum_rows = kInt16MatrixTileRows / 2 + 1;
  result.required_shared_bytes =
      q6_k ? kQ6KInt16MatrixTileSharedBytes : kInt16MatrixTileSharedBytes;
  result.required_feature_bits |= kInt8Matrix;
  result.candidate_set_revision =
      kernel == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64 ||
              kernel == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64
          ? kQ4KInt16CandidateRevision
      : q6_k ? kQ6KInt16CandidateRevision
             : kQ5KInt16CandidateRevision;
  return result;
}

constexpr VulkanKernelRequirement
make_int16_k_direct_requirement(VulkanKernelId kernel) {
  auto result = make_int8_requirement(kernel, 32, 8, 1);
  result.candidate_set_revision =
      kernel == VulkanKernelId::QuantizedQ4_KInt16InputDirect
          ? kQ4KInt16CandidateRevision
      : kernel == VulkanKernelId::QuantizedQ5_KInt16InputDirect
          ? kQ5KInt16CandidateRevision
          : kQ6KInt16CandidateRevision;
  return result;
}

// Register accumulators reuse the existing decoder, conversion and final tree.
// Leave the row-eight deterministic choice intact; only wider logical M tunes
// the additional row-sixteen module.
constexpr VulkanKernelRequirement
make_int16_row16_requirement(VulkanKernelId kernel) {
  constexpr std::uint32_t row_tile = 16;
  auto result = make_int8_requirement(kernel, 32, row_tile, 4);
  result.minimum_rows = row_tile / 2 + 1;
  result.candidate_set_revision =
      kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow16
          ? kQ4KInt16CandidateRevision
      : kernel == VulkanKernelId::QuantizedQ5_KInt16InputRow16
          ? kQ5KInt16CandidateRevision
      : kernel == VulkanKernelId::QuantizedQ6_KInt16InputRow16
          ? kQ6KInt16CandidateRevision
      : kernel == VulkanKernelId::QuantizedQ5_0Int16InputRow16 ? 7
      : kernel == VulkanKernelId::QuantizedQ8_0Int16InputRow16 ? 4
                                                               : 3;
  return result;
}

constexpr VulkanKernelRequirement
make_int16_row1_requirement(VulkanKernelId kernel) {
  const bool local64 = is_ordinary_int16_row1_local64_kernel(kernel);
  const bool local128 = is_ordinary_int16_row1_local128_kernel(kernel);
  auto result =
      make_int8_requirement(kernel, local128 ? 128 : local64 ? 64 : 32, 1, 99);
  result.maximum_rows = 1;
  result.exact_rows = 1;
  result.candidate_set_revision =
      local128 ? 8
      : kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow1Local64 ? 7
      : kernel == VulkanKernelId::QuantizedQ6_KInt16InputRow1Local64 ? 6
      : kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow1Column1 ? 6
      : kernel == VulkanKernelId::QuantizedQ6_KInt16InputRow1Column1 ? 5
      : kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow1 ? 5
                                                                 : 4;
  return result;
}

constexpr std::array<VulkanKernelRequirement, 8> kQ8Act1Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8InputDirect, 32, 8,
                          1),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row8,
                          64, 8, 2),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row8,
                          32, 8, 3),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row8,
                          64, 8, 4),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local32Column2Row4,
                          32, 4, 5),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row4,
                          64, 4, 6),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row4,
                          32, 4, 7),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row4,
                          64, 4, 8),
}};

constexpr VulkanKernelRequirement make_int16_register_tile_requirement(
    VulkanKernelId kernel, std::size_t rows, std::size_t shared_bytes,
    std::uint32_t deterministic_rank) {
  auto requirement = make_int8_requirement(
      kernel, kInt16RegisterTileLanes, rows, deterministic_rank);
  requirement.minimum_rows = kInt16RegisterTileRows + 1;
  requirement.maximum_rows = kInt16RegisterTileMaximumRows;
  requirement.required_shared_bytes = shared_bytes;
  requirement.minimum_api_version = make_api_version(1, 3);
  requirement.candidate_set_revision = kPackedPrefillCandidateRevision;
  return requirement;
}

constexpr VulkanKernelRequirement make_packed_prefill_matrix_requirement(
    VulkanKernelId kernel, PackedPrefillMatrixShape shape, std::uint32_t rank) {
  auto requirement = make_q5_0_requirement(
      kernel, shape.rows, shape.shared_bytes, shape.rows,
      kInt16RegisterTileMaximumRows, 0, 0, 0, 0, false, rank);
  requirement.supported_computation_modes =
      vulkan_kernel_computation_mode_bit(ComputationMode::Performance);
  requirement.supported_input_storage_modes = kFloat32ActivationStorage;
  requirement.supported_output_storage_modes = kFloat32ActivationStorage;
  requirement.minimum_api_version = make_api_version(1, 3);
  requirement.required_feature_bits |= kPackedPrefillMatrix;
  requirement.required_descriptor_alignment_bytes = 16;
  requirement.candidate_set_revision = kPackedPrefillCandidateRevision;
  return requirement;
}

// Build the requirements in exactly the same order as the physical
// inventory. The lookup by stable kernel ID authenticates this same slice.
constexpr auto kPackedPrefillRequirements = [] {
  using Tile = QuantizedVulkanWorkgroupGeometry;
  std::array<VulkanKernelRequirement, kPackedPrefillKernels.size()> result{};
  for (std::size_t i = 0; i < result.size(); ++i) {
    const auto &entry = kPackedPrefillKernels[i];
    switch (entry.geometry) {
    case Tile::Int16RegisterTile32x64:
      result[i] = make_int16_register_tile_requirement(
          entry.kernel, kInt16RegisterTileRows, kInt16RegisterTileSharedBytes, 2);
      break;
    case Tile::Int16RegisterTile64x64:
      result[i] = make_int16_register_tile_requirement(
          entry.kernel, kInt16RegisterTile64Rows, kInt16RegisterTile64SharedBytes,
          i && kPackedPrefillKernels[i - 1].format == entry.format ? 3 : 2);
      break;
    case Tile::PackedPrefillMatrix128x128:
      result[i] = make_packed_prefill_matrix_requirement(
          entry.kernel, kQ4KPrefillMatrix128, 0);
      break;
    case Tile::PackedPrefillMatrix128x64:
      result[i] = make_packed_prefill_matrix_requirement(
          entry.kernel, kQ6KPrefillMatrix128, 0);
      break;
    case Tile::PackedPrefillMatrix256x128:
      result[i] = make_packed_prefill_matrix_requirement(
          entry.kernel, kPackedPrefillMatrix256, 1);
      break;
    default:
      throw "unsupported packed prefill geometry";
    }
  }
  return result;
}();

constexpr std::array<VulkanKernelRequirement, 53> kKvr1_5Registry{{
    make_int16_q5_direct_requirement(),
    make_int16_cooperative_requirement(
        VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16),
    make_int16_q5_direct_input_requirement(),
    make_int16_q5_cooperative64_requirement(),
    make_int16_q5_cooperative_row24_requirement(),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ5_0Int16InputRow16),
    make_int16_q8_direct_requirement(),
    make_int16_cooperative_requirement(
        VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ8_0Int16InputRow16),
    make_int8_requirement(VulkanKernelId::QuantizedQ4_0Int16InputDirect, 32, 8,
                          1),
    make_int8_requirement(VulkanKernelId::QuantizedQ5_1Int16InputDirect, 32, 8,
                          1),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ5_1Int16InputRow16),
    make_int16_k_direct_requirement(
        VulkanKernelId::QuantizedQ6_KInt16InputDirect),
    make_int16_cooperative_requirement(
        VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ6_KInt16InputRow16),
    make_int16_k_matrix_requirement(
        VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64),
    make_int16_k_direct_requirement(
        VulkanKernelId::QuantizedQ4_KInt16InputDirect),
    make_int16_cooperative_requirement(
        VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16),
    make_int16_q4_k_cooperative64_requirement(),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ4_KInt16InputRow16),
    make_int16_k_row4_requirement(VulkanKernelId::QuantizedQ4_KInt16InputRow4),
    make_int16_k_matrix_requirement(
        VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64),
    make_int16_k_matrix_requirement(
        VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64),
    make_int16_k_direct_requirement(
        VulkanKernelId::QuantizedQ5_KInt16InputDirect),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ5_KInt16InputRow16),
    make_int16_k_row4_requirement(VulkanKernelId::QuantizedQ5_KInt16InputRow4),
    make_int16_k_matrix_requirement(
        VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64),
    make_int16_k_matrix_requirement(
        VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64),
    make_int8_requirement(VulkanKernelId::QuantizedMxfp4Int16InputDirect, 32, 8,
                          1),
    make_int8_requirement(VulkanKernelId::QuantizedQ3_KInt16InputDirect, 32, 8,
                          1),
    make_int16_row16_requirement(VulkanKernelId::QuantizedQ3_KInt16InputRow16),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ4_KInt16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ6_KInt16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ5_0Int16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ8_0Int16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ4_0Int16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ5_1Int16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ3_KInt16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedQ5_KInt16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedMxfp4Int16InputRow1),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ4_KInt16InputRow1Column1),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ6_KInt16InputRow1Column1),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ4_KInt16InputRow1Local64),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ6_KInt16InputRow1Local64),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ4_KInt16InputRow1Local128),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ6_KInt16InputRow1Local128),
    make_int8_requirement(VulkanKernelId::QuantizedIQ4_NLInt16InputDirect, 32,
                          8, 1),
    make_int16_row16_requirement(
        VulkanKernelId::QuantizedIQ4_NLInt16InputRow16),
    make_int8_requirement(VulkanKernelId::QuantizedIQ4_XSInt16InputDirect, 32,
                          8, 1),
    make_int16_row16_requirement(
        VulkanKernelId::QuantizedIQ4_XSInt16InputRow16),
    make_int16_row1_requirement(VulkanKernelId::QuantizedIQ4_NLInt16InputRow1),
    make_int16_row1_requirement(VulkanKernelId::QuantizedIQ4_XSInt16InputRow1),
    make_int16_row1_requirement(
        VulkanKernelId::QuantizedQ5_KInt16InputRow1Local128),
}};

// Q3_K uses the common two-half signed-scale dot with no new tile policy.
constexpr std::array<VulkanKernelRequirement, 1> kQ3_KInt8Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ3_KInt8InputDirect, 32, 8,
                          1),
}};

// The Q8_0 block is one binary16 scale plus 32 signed bytes. Its integer
// consumer shares the converted-input resource contract, not the Q5 decoder.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext1Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ8_0Int8InputDirect, 32, 8,
                          1),
}};

// Q4_0 has a distinct signed-nibble decoder but the same converted-input
// resource and complete-M workgroup contract as the Q8_0 candidate.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext2Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ4_0Int8InputDirect, 32, 8,
                          1),
}};

// Q5_1 has one affine-minimum consumer under the same bounded converted-input
// descriptor and workgroup contract as the other simple block formats.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext3Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ5_1Int8InputDirect, 32, 8,
                          1),
}};

// Q6_K retains eight 32-value input blocks per physical source block, with
// two separately scaled half-dots per converted-input block.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext4Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ6_KInt8InputDirect, 32, 8,
                          1),
}};

// Q4_K uses the common converted-input tile with a separate affine correction
// for each of the eight 32-weight subblocks in one physical source block.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext5Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ4_KInt8InputDirect, 32, 8,
                          1),
}};

// Q5_K retains Q4_K's bounded affine dot but reads the separate high plane.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext7BRegistry{{
    make_int8_requirement(VulkanKernelId::QuantizedQ5_KInt8InputDirect, 32, 8,
                          1),
}};

// The nonuniform MXFP4 E2M1 codebook is doubled to signed integer bytes and
// rescaled by its separately bound E8M0 exponent after each bounded dot.
constexpr std::array<VulkanKernelRequirement, 1> kQ8Ext6Registry{{
    make_int8_requirement(VulkanKernelId::QuantizedMxfp4Int8InputDirect, 32, 8,
                          1),
}};

const VulkanKernelRequirement *find_requirement(VulkanKernelId kernel) {
  if (const auto *wide = packed_prefill_kernel(kernel))
    return &kPackedPrefillRequirements[wide - kPackedPrefillKernels.data()];
  const auto found = std::find_if(
      kQ5_0Registry.begin(), kQ5_0Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (found != kQ5_0Registry.end())
    return &*found;
  const auto int8 = std::find_if(
      kQ8Act1Registry.begin(), kQ8Act1Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (int8 != kQ8Act1Registry.end())
    return &*int8;
  const auto int16 = std::find_if(
      kKvr1_5Registry.begin(), kKvr1_5Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (int16 != kKvr1_5Registry.end())
    return &*int16;
  const auto q8 = std::find_if(
      kQ8Ext1Registry.begin(), kQ8Ext1Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q8 != kQ8Ext1Registry.end())
    return &*q8;
  const auto q4 = std::find_if(
      kQ8Ext2Registry.begin(), kQ8Ext2Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q4 != kQ8Ext2Registry.end())
    return &*q4;
  const auto q5_1 = std::find_if(
      kQ8Ext3Registry.begin(), kQ8Ext3Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q5_1 != kQ8Ext3Registry.end())
    return &*q5_1;
  const auto q6 = std::find_if(
      kQ8Ext4Registry.begin(), kQ8Ext4Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q6 != kQ8Ext4Registry.end())
    return &*q6;
  const auto q4_k = std::find_if(
      kQ8Ext5Registry.begin(), kQ8Ext5Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q4_k != kQ8Ext5Registry.end())
    return &*q4_k;
  const auto q5_k = std::find_if(
      kQ8Ext7BRegistry.begin(), kQ8Ext7BRegistry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q5_k != kQ8Ext7BRegistry.end())
    return &*q5_k;
  const auto q3 = std::find_if(
      kQ3_KInt8Registry.begin(), kQ3_KInt8Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  if (q3 != kQ3_KInt8Registry.end())
    return &*q3;
  const auto mxfp4 = std::find_if(
      kQ8Ext6Registry.begin(), kQ8Ext6Registry.end(),
      [&](const auto &candidate) { return candidate.kernel == kernel; });
  return mxfp4 != kQ8Ext6Registry.end() ? &*mxfp4 : nullptr;
}

struct NormalizedCandidateSet {
  std::array<VulkanKernelId, kMaximumVulkanKernelCandidates> kernels{};
  std::size_t count = 0;
  std::uint32_t revision = 0;
};

// Normalizes registry membership without making caller order part of the
// candidate-set identity. Every supplied record must be the canonical record.
bool normalize_candidates(std::span<const VulkanKernelRequirement> candidates,
                          NormalizedCandidateSet &result) noexcept {
  if (candidates.empty() || candidates.size() > kMaximumVulkanKernelCandidates)
    return false;
  result = {};
  result.count = candidates.size();
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const auto *canonical = find_requirement(candidates[index].kernel);
    if (!canonical || *canonical != candidates[index] ||
        !canonical->candidate_set_revision ||
        (index != 0 && canonical->candidate_set_revision != result.revision))
      return false;
    result.revision = canonical->candidate_set_revision;
    result.kernels[index] = canonical->kernel;
  }
  std::sort(result.kernels.begin(), result.kernels.begin() + result.count,
            [](VulkanKernelId left, VulkanKernelId right) {
              return static_cast<std::uint32_t>(left) <
                     static_cast<std::uint32_t>(right);
            });
  return std::adjacent_find(result.kernels.begin(),
                            result.kernels.begin() + result.count) ==
         result.kernels.begin() + result.count;
}

bool descriptor_alignments_match(const VulkanKernelSelectionRequest &request,
                                 std::size_t alignment) noexcept {
  if (!std::has_single_bit(alignment))
    return false;
  const auto aligned = [alignment](std::size_t guarantee) {
    return std::has_single_bit(guarantee) && guarantee >= alignment;
  };
  return aligned(request.weight_descriptor_alignment_bytes) &&
         aligned(request.scale_descriptor_alignment_bytes) &&
         aligned(request.input_descriptor_alignment_bytes) &&
         (!request.has_bias ||
          aligned(request.bias_descriptor_alignment_bytes)) &&
         aligned(request.output_descriptor_alignment_bytes);
}

bool shape_matches(const VulkanKernelRequirement &candidate,
                   const VulkanKernelSelectionRequest &request) noexcept {
  if (request.rows < candidate.minimum_rows ||
      request.rows > candidate.maximum_rows ||
      (candidate.exact_rows && request.rows != candidate.exact_rows) ||
      (candidate.exact_k && request.k != candidate.exact_k) ||
      (candidate.exact_blocks_per_row &&
       request.blocks_per_row != candidate.exact_blocks_per_row) ||
      (candidate.requires_n_greater_k && request.n <= request.k) ||
      (is_packed_prefill_matrix_kernel(candidate.kernel) &&
       request.k % packed_prefill_kernel(candidate.kernel)->matrix_block_values() != 0) ||
      (candidate.requires_integral_packed_k && !request.integral_packed_k))
    return false;
  if (candidate.minimum_n_to_k_ratio) {
    if (!request.k || request.n / request.k < candidate.minimum_n_to_k_ratio)
      return false;
  }
  return descriptor_alignments_match(
             request, candidate.required_descriptor_alignment_bytes) &&
         (!request.padded_input_stride ||
          candidate.supports_padded_input_stride) &&
         (!request.padded_output_stride ||
          candidate.supports_padded_output_stride) &&
         (!request.has_bias || candidate.supports_bias) &&
         (!request.partial_n || candidate.supports_partial_n) &&
         (!request.partial_k || candidate.supports_partial_k);
}

// Rejects unsupported cross-format pairs before a candidate can claim an
// optimized native-storage module.
bool numerical_contract_matches(
    const VulkanKernelRequirement &candidate,
    const VulkanKernelSelectionRequest &request,
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  const auto input_bit = vulkan_kernel_storage_mode_bit(request.input_storage);
  const auto output_bit =
      vulkan_kernel_storage_mode_bit(request.output_storage);
  const auto computation_bit =
      vulkan_kernel_computation_mode_bit(request.computation_mode);
  if (!(candidate.supported_input_storage_modes & input_bit) ||
      !(candidate.supported_output_storage_modes & output_bit) ||
      !(candidate.supported_computation_modes & computation_bit))
    return false;
  if (request.input_storage != request.output_storage &&
      request.input_storage != ActivationStorageMode::Float32 &&
      request.output_storage != ActivationStorageMode::Float32)
    return false;
  const auto uses = [&](ActivationStorageMode mode) {
    return request.input_storage == mode || request.output_storage == mode;
  };
  if (uses(ActivationStorageMode::Float16) &&
      (!capability.storage_buffer_16bit || !capability.float16))
    return false;
  if (uses(ActivationStorageMode::BFloat16) &&
      (!capability.storage_buffer_16bit ||
       (!capability.bfloat16 && !capability.shader_int16)))
    return false;
  return true;
}

bool capability_matches(
    const VulkanKernelRequirement &candidate,
    const VulkanKernelSelectionRequest &request,
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  if (candidate.required_feature_bits & ~kKnownFeatureBits)
    return false;
  const auto needs_feature = [&](VulkanKernelRequiredFeature feature) {
    return (candidate.required_feature_bits &
            static_cast<std::uint32_t>(feature)) != 0;
  };
  const auto local_invocations =
      static_cast<std::uint64_t>(candidate.local_size_x) *
      static_cast<std::uint64_t>(candidate.local_size_y) *
      static_cast<std::uint64_t>(candidate.local_size_z);
  if (needs_feature(VulkanKernelRequiredFeature::PackedPrefillMatrix)) {
    using Tile = QuantizedVulkanWorkgroupGeometry;
    const auto *entry = packed_prefill_kernel(candidate.kernel);
    if (!entry)
      return false;
    switch (entry->geometry) {
    case Tile::PackedPrefillMatrix128x128:
      if (!capability.cooperative_matrix_projection_128x128x32) return false;
      break;
    case Tile::PackedPrefillMatrix128x64:
      if (!capability.cooperative_matrix_projection_128x64x64) return false;
      break;
    case Tile::PackedPrefillMatrix256x128:
      if (!capability.cooperative_matrix_projection_256x128x32) return false;
      break;
    default:
      return false;
    }
    // Q4_K and Q5_K are vector-aligned. Other decoders use halfword
    // loads so consecutive blocks can have distinct word alignments.
    using Format = QuantizedVulkanKernelPhysicalFormat;
    if (entry->format != Format::GgufQ4_K && entry->format != Format::GgufQ5_K &&
        !(capability.shader_int16 && capability.storage_buffer_16bit))
      return false;
  }
  if (capability.api_version < candidate.minimum_api_version ||
      (needs_feature(VulkanKernelRequiredFeature::ShaderInt32) &&
       !capability.shader_int32) ||
      (needs_feature(VulkanKernelRequiredFeature::ShaderFloat32) &&
       !capability.shader_float32) ||
      (needs_feature(VulkanKernelRequiredFeature::ShaderIntegerDotProduct) &&
       !capability.integer_dot) ||
      (needs_feature(VulkanKernelRequiredFeature::CooperativeMatrixInt8_16x64x32) &&
       !(is_int16_matrix_tile_local64_kernel(candidate.kernel)
             ? capability.cooperative_matrix_int8_16x64x32_local64
             : capability.cooperative_matrix_int8_16x64x32)) ||
      local_invocations > capability.max_workgroup_invocations ||
      candidate.local_size_x > capability.max_workgroup_size_x ||
      candidate.local_size_y > capability.max_workgroup_size_y ||
      candidate.local_size_z > capability.max_workgroup_size_z ||
      candidate.required_shared_bytes >
          capability.max_compute_shared_memory_size)
    return false;
  const auto computation_index =
      static_cast<std::size_t>(request.computation_mode);
  const auto required_extension =
      candidate.required_extension_by_computation_mode[computation_index];
  switch (required_extension) {
  case VulkanKernelRequiredExtension::None:
    break;
  case VulkanKernelRequiredExtension::ShaderFloatControlsCoreOrExtension:
    if (capability.float_controls.source ==
        VulkanFloatControlsSource::Unavailable)
      return false;
    break;
  default:
    return false;
  }
  return supports_vulkan_float_controls(
      capability,
      candidate.float_controls_by_computation_mode[computation_index]);
}

} // namespace

VulkanKernelSelectionAuthority::VulkanKernelSelectionAuthority(
    VulkanKernelRequirement requirement, VulkanKernelSelectionRequest request,
    std::array<VulkanKernelId, kMaximumVulkanKernelCandidates> candidates,
    std::size_t candidate_count, std::uint32_t candidate_set_revision,
    VulkanComputeCapabilitySnapshot capability) noexcept
    : requirement_(requirement), request_(request), candidates_(candidates),
      candidate_count_(candidate_count),
      candidate_set_revision_(candidate_set_revision), capability_(capability),
      valid_(true) {}

VulkanKernelSelectionAuthority::operator bool() const noexcept {
  return valid_;
}

const VulkanKernelRequirement &
VulkanKernelSelectionAuthority::requirement() const {
  if (!valid_)
    throw std::logic_error("Vulkan kernel selection authority is invalid");
  return requirement_;
}

const VulkanKernelSelectionRequest &
VulkanKernelSelectionAuthority::request() const {
  if (!valid_)
    throw std::logic_error("Vulkan kernel selection authority is invalid");
  return request_;
}

bool VulkanKernelSelectionAuthority::validates(
    const VulkanKernelSelectionRequest &request,
    std::span<const VulkanKernelRequirement> candidates,
    const VulkanComputeCapabilitySnapshot &capability) const noexcept {
  NormalizedCandidateSet normalized;
  if (!valid_ || request_ != request || capability_ != capability ||
      !normalize_candidates(candidates, normalized) ||
      normalized.count != candidate_count_ ||
      normalized.revision != candidate_set_revision_ ||
      !std::equal(normalized.kernels.begin(),
                  normalized.kernels.begin() + normalized.count,
                  candidates_.begin()))
    return false;
  const auto *canonical = find_requirement(requirement_.kernel);
  return canonical && *canonical == requirement_ &&
         std::find(candidates_.begin(), candidates_.begin() + candidate_count_,
                   requirement_.kernel) !=
             candidates_.begin() + candidate_count_ &&
         requirement_.operation == request.operation &&
         numerical_contract_matches(requirement_, request, capability) &&
         shape_matches(requirement_, request) &&
         capability_matches(requirement_, request, capability);
}

std::span<const VulkanKernelRequirement>
q5_0_vulkan_kernel_requirement_registry() noexcept {
  return kQ5_0Registry;
}

std::span<const VulkanKernelRequirement>
q8act1_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Act1Registry;
}

const VulkanKernelRequirement &
packed_prefill_requirement(const PackedPrefillKernel &entry) {
  const auto *canonical = packed_prefill_kernel(entry.kernel);
  if (!canonical || canonical->format != entry.format ||
      canonical->geometry != entry.geometry)
    throw std::invalid_argument("unknown packed prefill kernel");
  return kPackedPrefillRequirements[canonical - kPackedPrefillKernels.data()];
}

std::span<const VulkanKernelRequirement> packed_prefill_requirements(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  const auto family = packed_prefill_kernels(format);
  if (family.empty())
    return {};
  return std::span(kPackedPrefillRequirements).subspan(
      family.data() - kPackedPrefillKernels.data(), family.size());
}

std::span<const VulkanKernelRequirement>
kvr1_5_vulkan_kernel_requirement_registry(VulkanKernelId kernel) {
  if (const auto *wide = packed_prefill_kernel(kernel))
    return packed_prefill_requirements(wide->format);
  // Grouped consumers are not complete-M candidates. Every returned span is
  // a view of this canonical inventory; growing one family cannot shift an
  // unrelated family's row-one or format selection.
  const auto find = [](VulkanKernelId id) {
    return std::find_if(kKvr1_5Registry.begin(), kKvr1_5Registry.end(),
                        [id](const auto &entry) { return entry.kernel == id; });
  };
  const auto selected = find(kernel);
  if (selected == kKvr1_5Registry.end())
    throw std::invalid_argument("kernel is not a block-32 INT16 consumer");
  const auto family = [&](VulkanKernelId first, std::size_t count) {
    return std::span<const VulkanKernelRequirement>(&*find(first), count);
  };
  if (kernel == VulkanKernelId::QuantizedQ5_0Int16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16 ||
      kernel ==
          VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64 ||
      kernel == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64 ||
      kernel == VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64 ||
      kernel == VulkanKernelId::QuantizedQ5_0Int16InputRow16)
    return family(VulkanKernelId::QuantizedQ5_0Int16InputDirect, 6);
  if (kernel == VulkanKernelId::QuantizedQ8_0Int16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16 ||
      kernel == VulkanKernelId::QuantizedQ8_0Int16InputRow16)
    return family(VulkanKernelId::QuantizedQ8_0Int16InputDirect, 3);
  if (kernel == VulkanKernelId::QuantizedQ6_KInt16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16 ||
      kernel == VulkanKernelId::QuantizedQ6_KInt16InputRow16 ||
      kernel == VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64)
    return family(VulkanKernelId::QuantizedQ6_KInt16InputDirect, 4);
  if (kernel == VulkanKernelId::QuantizedQ4_KInt16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16 ||
      kernel == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64 ||
      kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow16 ||
      kernel == VulkanKernelId::QuantizedQ4_KInt16InputRow4 ||
      kernel == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64 ||
      kernel == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64)
    return family(VulkanKernelId::QuantizedQ4_KInt16InputDirect, 7);
  if (kernel == VulkanKernelId::QuantizedQ3_KInt16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ3_KInt16InputRow16)
    return family(VulkanKernelId::QuantizedQ3_KInt16InputDirect, 2);
  if (kernel == VulkanKernelId::QuantizedQ5_1Int16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ5_1Int16InputRow16)
    return family(VulkanKernelId::QuantizedQ5_1Int16InputDirect, 2);
  if (kernel == VulkanKernelId::QuantizedQ5_KInt16InputDirect ||
      kernel == VulkanKernelId::QuantizedQ5_KInt16InputRow16 ||
      kernel == VulkanKernelId::QuantizedQ5_KInt16InputRow4 ||
      kernel == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64 ||
      kernel == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64)
    return family(VulkanKernelId::QuantizedQ5_KInt16InputDirect, 5);
  if (kernel == VulkanKernelId::QuantizedIQ4_NLInt16InputDirect ||
      kernel == VulkanKernelId::QuantizedIQ4_NLInt16InputRow16)
    return family(VulkanKernelId::QuantizedIQ4_NLInt16InputDirect, 2);
  if (kernel == VulkanKernelId::QuantizedIQ4_XSInt16InputDirect ||
      kernel == VulkanKernelId::QuantizedIQ4_XSInt16InputRow16)
    return family(VulkanKernelId::QuantizedIQ4_XSInt16InputDirect, 2);
  return {&*selected, 1};
}

std::span<const VulkanKernelRequirement>
q3_k_int8_vulkan_kernel_requirement_registry() noexcept {
  return kQ3_KInt8Registry;
}

std::span<const VulkanKernelRequirement>
q8ext1_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext1Registry;
}

std::span<const VulkanKernelRequirement>
q8ext2_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext2Registry;
}

std::span<const VulkanKernelRequirement>
q8ext3_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext3Registry;
}

std::span<const VulkanKernelRequirement>
q8ext4_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext4Registry;
}

std::span<const VulkanKernelRequirement>
q8ext5_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext5Registry;
}

std::span<const VulkanKernelRequirement>
q8ext6_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext6Registry;
}

std::span<const VulkanKernelRequirement>
q8ext7b_vulkan_kernel_requirement_registry() noexcept {
  return kQ8Ext7BRegistry;
}

VulkanKernelSelectionAuthority select_vulkan_kernel_requirement(
    std::span<const VulkanKernelRequirement> candidates,
    const VulkanKernelSelectionRequest &request,
    const VulkanComputeCapabilitySnapshot &capability,
    std::optional<VulkanKernelId> preferred) {
  if (!valid_activation_storage_mode(request.input_storage) ||
      !valid_activation_storage_mode(request.output_storage) ||
      !valid_computation_mode(request.computation_mode) || !request.rows ||
      !request.k || !request.n || !request.blocks_per_row)
    throw std::invalid_argument("Vulkan kernel selection request is invalid");

  NormalizedCandidateSet normalized;
  if (!normalize_candidates(candidates, normalized))
    throw std::invalid_argument("Vulkan kernel candidate set is not canonical");

  const VulkanKernelRequirement *selected = nullptr;
  bool preferred_eligible = false;
  for (const auto &candidate_record : candidates) {
    const auto *candidate = find_requirement(candidate_record.kernel);
    validate_vulkan_kernel_identity(vulkan_kernel_identity(candidate->kernel));
    if (candidate->kernel_semantic_revision !=
        vulkan_kernel_identity(candidate->kernel).revision())
      throw std::logic_error(
          "Vulkan kernel registry semantic revision is inconsistent");
    if (!vulkan_kernel_requirement_is_eligible(*candidate, request, capability))
      continue;
    if (preferred && candidate->kernel == *preferred) {
      selected = candidate;
      preferred_eligible = true;
      continue;
    }
    if (preferred_eligible)
      continue;
    if (!selected ||
        candidate->deterministic_rank < selected->deterministic_rank ||
        (candidate->deterministic_rank == selected->deterministic_rank &&
         static_cast<std::uint32_t>(candidate->kernel) <
             static_cast<std::uint32_t>(selected->kernel)))
      selected = candidate;
  }
  if (!selected)
    throw std::invalid_argument(
        "no Vulkan kernel satisfies the requested storage, computation mode, "
        "capability, resource, and shape contract");
  if (preferred && !preferred_eligible)
    throw std::invalid_argument(
        "preferred Vulkan kernel is not eligible for this request");
  return {*selected,           request,   normalized.kernels, normalized.count,
          normalized.revision, capability};
}

bool vulkan_kernel_requirement_is_eligible(
    const VulkanKernelRequirement &candidate,
    const VulkanKernelSelectionRequest &request,
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  const auto *canonical_identity = find_requirement(candidate.kernel);
  if (!canonical_identity ||
      candidate.kernel_semantic_revision !=
          vulkan_kernel_identity(candidate.kernel).revision() ||
      !valid_activation_storage_mode(request.input_storage) ||
      !valid_activation_storage_mode(request.output_storage) ||
      !valid_computation_mode(request.computation_mode) || !request.rows ||
      !request.k || !request.n || !request.blocks_per_row)
    return false;
  return candidate.operation == request.operation &&
         numerical_contract_matches(candidate, request, capability) &&
         // shape_matches validates the selected shader's BDA alignment.
         // No operand is bound as a VkDescriptorBufferInfo offset.
         shape_matches(candidate, request) &&
         capability_matches(candidate, request, capability);
}

} // namespace vulformer
