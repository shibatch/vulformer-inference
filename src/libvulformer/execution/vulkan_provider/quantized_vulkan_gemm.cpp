#include "core/diagnostic_record.hpp"
#include "execution/vulkan_provider/vulkan_startup_cache.hpp"
#include "execution/vulkan_provider/quantized_vulkan_input_layout.hpp"
#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "core/identity/stable_identity.hpp"
#include "core/keyed_first_use.hpp"
#include "core/process_fatal.hpp"

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/quantized_vulkan_gemm.hpp"
#include "execution/vulkan_provider/quantized_vulkan_tuning_sweep.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/vulkan_invocation_operands.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"
#include "format/gguf/gguf_document.hpp"
#include <nlohmann/json.hpp>

#include "shaders/device_active_quantized_gemm_inventory.spv.hpp"
#include "shaders/dtype4_quantized_gemm_inventory.spv.hpp"
#include "shaders/dtype4b_q5_0_optimized_inventory.spv.hpp"
#include "shaders/expert_row_map.spv.hpp"
#include "shaders/expert_row_map_fixed.spv.hpp"
#include "shaders/four_bit_palette_grouped_c0_fixed.spv.hpp"
#include "shaders/four_bit_palette_grouped_c1_fixed.spv.hpp"
#include "shaders/four_bit_palette_m32_c0.spv.hpp"
#include "shaders/four_bit_palette_m32_c1.spv.hpp"
#include "shaders/four_bit_palette_m4_c0.spv.hpp"
#include "shaders/four_bit_palette_m4_c1.spv.hpp"
#include "shaders/grouped_expert_quantized_gemm_inventory.spv.hpp"
#include "shaders/q8act1_inventory.spv.hpp"
#include "shaders/quantized_gemm_inventory.spv.hpp"
#include "shaders/quantized_projection_argument_inventory.spv.hpp"
#include "shaders/silu_int16_input_convert_fixed.spv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <syncstream>
#include <utility>
#include <vector>

namespace vulformer {

// Only the first command of the first round initializes the synthetic
// operands. All timestamps and the private data remain live through the
// common completion fence, including a probe with a partial final tile.
struct QuantizedVulkanProbeInterval {
  std::shared_ptr<vk::UniqueQueryPool> queries;
  std::uint32_t first = 0;
  std::vector<VulkanBufferSlice> initialize;
};

namespace {

constexpr std::size_t kGgufDescriptorCount = 4;
constexpr std::size_t kMxfp4DescriptorCount = 5;
// The largest native payload layout adds a device-count binding and a
// current-argument bank. This bounds host metadata for compiled recipes; actual
// descriptor admission still follows the selected layout and device limits.
constexpr std::size_t kMaximumDescriptorCount = kMxfp4DescriptorCount + 2;
constexpr std::uint64_t kTransferSemanticIdentity = 0x51343254;
// Compiled M uses the low bits; bit31 remains the integer-partial diagnostic.
constexpr std::uint32_t kProjectionFixedVariant = std::uint32_t{1} << 29U;


// The numerical selector still supplies the native module. Its build recipe
// supplies the paired address representation, with no second kernel decision.
std::span<const std::uint32_t>
packed_projection_fixed_words(std::span<const std::uint32_t> native,
                              std::size_t binding) {
  for (const auto &module : kQuantizedProjectionArgumentShaders)
    if (module.native.data() == native.data() &&
        module.native.size() == native.size() &&
        module.argument_binding == binding && !module.fixed.empty())
      return module.fixed;
  throw std::logic_error("packed projection has no fixed-table module");
}

bool is_converted_input_accumulator(
    QuantizedVulkanAccumulatorStorageKind kind) noexcept {
  return kind == QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32 ||
         kind ==
             QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
}

QuantizedVulkanInputScratchLayout
converted_input_scratch_layout(QuantizedVulkanAccumulatorStorageKind kind,
                               std::size_t rows, std::size_t k) {
  if (kind == QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32)
    return quantized_vulkan_int16_input_scratch_layout(rows, k);
  return quantized_vulkan_int8_input_scratch_layout(rows, k);
}

// The ordinary converter assigns one eight-lane cluster to each block, while
// the fused SiLU converter assigns one 32-lane half-workgroup to each block.
// Both shapes expose the block reduction to the device instead of serializing
// its 32 values in one invocation.
std::size_t converted_input_group_count(std::size_t blocks,
                                        bool fused_silu_int16) {
  const auto blocks_per_group = fused_silu_int16 ? std::size_t{2} : 8U;
  const auto groups = checked::try_add(
      blocks / blocks_per_group,
      static_cast<std::size_t>(blocks % blocks_per_group != 0));
  if (!groups)
    throw std::overflow_error("Q8ACT1 conversion groups overflow");
  return groups.value();
}

// Maps one converted-input storage contract to the conversion dispatch that
// produces it.  The deferred physical-batch path must retain this identity
// together with the consumer; treating every converted input as INT8 would
// give an INT16 shader the wrong row stride and scale layout.
VulkanKernelId
converted_input_kernel_id(QuantizedVulkanAccumulatorStorageKind kind) {
  if (kind == QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32)
    return VulkanKernelId::Kvr1_3InputConversion;
  if (kind == QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32)
    return VulkanKernelId::Q8Act1InputConversion;
  throw std::invalid_argument(
      "converted-input accumulator has no conversion kernel");
}

// Selects the converter module bound to the same scratch representation as
// the retained consumer. Deferred tuning may choose a different representation
// for each physical row count, so this mapping is part of that row authority.
std::span<const std::uint32_t>
converted_input_shader_words(QuantizedVulkanAccumulatorStorageKind kind,
                             std::size_t storage_index) {
  if (kind == QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32)
    return kKvr1_3ConvertFixedModules[storage_index];
  if (kind == QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32)
    return kQ8Act1ConvertFixedModules[storage_index];
  throw std::invalid_argument(
      "converted-input accumulator has no conversion shader");
}

// Returns the canonical retained INT8 family for one packed format. This is
// shared by explicit experimental selection and preparation validation so a
// caller cannot reconstruct candidate membership from a kernel number.
std::span<const VulkanKernelRequirement>
int8_input_requirement_registry(QuantizedVulkanKernelPhysicalFormat format) {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette Vulkan production kernel is not connected");
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return q8act1_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return q8ext1_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return q8ext2_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return q8ext3_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return q8ext4_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return q8ext5_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return q3_k_int8_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return q8ext7b_vulkan_kernel_requirement_registry();
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return q8ext6_vulkan_kernel_requirement_registry();
  default:
    throw std::invalid_argument(
        "packed format has no retained INT8 input family");
  }
}

[[noreturn]] void admitted_fault(const vulformer::SourceLocation location =
                                     vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("quantized Vulkan GEMM", location);
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}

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

std::size_t checked_row_extent(std::size_t rows, std::size_t stride,
                               std::size_t width, const char *message) {
  require(rows != 0 && stride >= width && width != 0, message);
  return checked_add(checked_multiply(rows - 1, stride, message), width,
                     message);
}

std::uint32_t checked_u32(std::size_t value, const char *message) {
  if (value > std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error(message);
  return static_cast<std::uint32_t>(value);
}

// Conversion geometry belongs to the packed representation, independently of
// whether its consumer is ordinary, deferred, or device-selected. Keep shader
// index bounds and the common conversion ABI identical at all preparation
// entries.
struct ConvertedInputPlan {
  QuantizedVulkanConversionPushConstants push;
  std::uint32_t groups;
};

ConvertedInputPlan
plan_converted_input(const VulkanRuntime &runtime, std::size_t rows,
                     std::size_t k, std::size_t input_stride,
                     const QuantizedVulkanInputScratchLayout &layout,
                     bool fused_silu) {
  const auto blocks = checked_multiply(rows, layout.blocks_per_row,
                                       "converted input block count overflows");
  (void)checked_u32(blocks, "converted input block count exceeds shader range");
  (void)checked_u32(checked_row_extent(rows, input_stride, k,
                                       "converted input extent overflows"),
                    "converted input extent exceeds shader range");
  (void)checked_u32(layout.bytes / sizeof(std::uint32_t),
                    "converted scratch exceeds shader range");
  const auto groups = converted_input_group_count(blocks, fused_silu);
  const auto &capability = runtime.capability_snapshot();
  require(groups != 0 && groups <= capability.max_workgroup_count_x &&
              capability.max_workgroup_invocations >= 64 &&
              capability.max_workgroup_size_x >= 64,
          "Q8ACT1 conversion dispatch exceeds device limits");
  return {
      {checked_u32(rows, "converted input rows exceed shader range"),
       checked_u32(k, "converted input K exceeds shader range"),
       checked_u32(input_stride, "converted input stride exceeds shader range"),
       checked_u32(layout.row_stride_words,
                   "converted scratch stride exceeds shader range"),
       0u, 0u},
      checked_u32(groups, "converted input dispatch exceeds shader range")};
}

struct FormatGeometry {
  std::size_t block_values;
  std::size_t block_bytes;
  std::size_t descriptor_count;
  bool has_scale_payload;
};

struct DescriptorPlan {
  std::size_t count = 0;
  std::size_t blocks = 0;
  std::optional<std::size_t> scales;
  std::size_t input = 0;
  std::size_t bias = 0;
  std::size_t output = 0;
  std::optional<std::size_t> vector_input;
};

DescriptorPlan
descriptor_plan(const FormatGeometry &geometry,
                const QuantizedVulkanCompleteMVariantIdentity &variant,
                bool deferred_complete_m = false) {
  if (geometry.has_scale_payload)
    return {geometry.descriptor_count, 0, 1, 2, 3, 4, std::nullopt};
  if (variant.physical_format ==
          QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
      // A deferred operation may change from an integer consumer to a
      // floating vector-input consumer at another M. Its table and descriptor
      // lease must cover both layouts before admission, regardless of the
      // initially selected kernel. Retargeting updates this input alias too.
      (deferred_complete_m || variant.workgroup_geometry ==
           QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64 ||
       variant.workgroup_geometry ==
           QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64))
    return {5, 0, std::nullopt, 1, 2, 3, 4};
  return {geometry.descriptor_count, 0, std::nullopt, 1, 2, 3, std::nullopt};
}

FormatGeometry format_geometry(
    QuantizedVulkanKernelPhysicalFormat format,
    std::optional<QuantizedVulkanFourBitPaletteLayout> palette = std::nullopt) {
  if (format == QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette) {
    require(palette && (palette->group_width == 16 ||
                        palette->group_width == 32),
            "common palette Vulkan geometry is missing");
    return {palette->group_width, palette->group_width / 2,
            kGgufDescriptorCount, false};
  }
  require(!palette, "ordinary Vulkan format carries common palette layout");
  std::optional<std::uint32_t> ggml_type;
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette Vulkan production kernel is not connected");
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
    ggml_type = 0;
    break;
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    ggml_type = 30;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    ggml_type = 1;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    ggml_type = 2;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    ggml_type = 6;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    ggml_type = 7;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    ggml_type = 8;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    ggml_type = 12;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    ggml_type = 11;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    ggml_type = 20;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    ggml_type = 23;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    ggml_type = 13;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    ggml_type = 14;
    break;
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return {32, 16, kMxfp4DescriptorCount, true};
  }
  if (ggml_type) {
    const auto geometry = gguf::Document::tensor_type_geometry(*ggml_type);
    if (geometry)
      return {static_cast<std::size_t>(geometry->block_values),
              static_cast<std::size_t>(geometry->block_bytes),
              kGgufDescriptorCount, false};
  }
  throw std::invalid_argument("Q4.2 physical format is unsupported");
}

VulkanKernelId kernel_id(const QuantizedVulkanCompleteMVariantIdentity &value) {
  const auto capacity = value.row_capacity;
  switch (value.physical_format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    return capacity <= 4 ? VulkanKernelId::CommonFourBitPaletteGemm4
                         : VulkanKernelId::CommonFourBitPaletteGemm32;
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    if (capacity == 4)
      return VulkanKernelId::QuantizedF16Private4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedF16Private8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedF16Private16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedF16Private32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ4_0Private4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ4_0Private8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ4_0Private16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ4_0Private32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64)
      return VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64;
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64)
      return VulkanKernelId::QuantizedQ5_0RowTile1OutputTile4BlockKLocal64;
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile6Local32)
      return VulkanKernelId::QuantizedQ5_0ScalarRowTile6BlockKLocal32;
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local32)
      return VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal32;
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64)
      return VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal64;
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ5_0Private4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ5_0Private8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ5_0Private16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ5_0Private32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ5_1Private4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ5_1Private8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ5_1Private16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ5_1Private32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ8_0Private4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ8_0Private8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ8_0Private16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ8_0Private32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ4_KPrivate4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ4_KPrivate8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ4_KPrivate16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ4_KPrivate32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ3_KPrivate4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ3_KPrivate8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ3_KPrivate16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ3_KPrivate32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    if (capacity == 4)
      return VulkanKernelId::QuantizedIQ4_NLPrivate4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedIQ4_NLPrivate8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedIQ4_NLPrivate16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedIQ4_NLPrivate32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    if (capacity == 4)
      return VulkanKernelId::QuantizedIQ4_XSPrivate4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedIQ4_XSPrivate8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedIQ4_XSPrivate16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedIQ4_XSPrivate32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ5_KPrivate4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ5_KPrivate8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ5_KPrivate16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ5_KPrivate32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    if (capacity == 4)
      return VulkanKernelId::QuantizedQ6_KPrivate4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedQ6_KPrivate8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedQ6_KPrivate16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedQ6_KPrivate32;
    break;
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    if (capacity == 4)
      return VulkanKernelId::QuantizedMxfp4Private4;
    if (capacity == 8)
      return VulkanKernelId::QuantizedMxfp4Private8;
    if (capacity == 16)
      return VulkanKernelId::QuantizedMxfp4Private16;
    if (capacity == 32)
      return VulkanKernelId::QuantizedMxfp4Private32;
    break;
  }
  throw std::invalid_argument("Q4.2 complete-M variant is unsupported");
}

// Uses the retained DTYPE selection when present; other packed formats keep
// their established identity mapping until their registry migration.
VulkanKernelId
selected_kernel_id(const QuantizedVulkanCompleteMVariantAuthority &authority) {
  if (const auto *selection = authority.kernel_selection())
    return selection->requirement().kernel;
  return kernel_id(authority.identity());
}

std::span<const std::uint32_t>
shader_words(const QuantizedVulkanCompleteMVariantIdentity &value) {
  require(value.compiled_active_rows != 0 && value.compiled_active_rows <= 32,
          "Q4.2 compiled active M is invalid");
  const auto index = value.compiled_active_rows - 1;
  switch (value.physical_format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    return value.row_capacity <= 4
               ? std::span<const std::uint32_t>(kFourBitPaletteM4C0Spv)
               : std::span<const std::uint32_t>(kFourBitPaletteM32C0Spv);
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    return kF16GemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return kQ4_0GemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64)
      return std::span<const std::uint32_t>(kQ5_0OutputParallelM1Spv);
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64)
      return kQ5_0RowTiledM2To32Spv[index - 1];
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile6Local32)
      return std::span<const std::uint32_t>(kQ5_0ScalarRowTiledM6Local32Spv);
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local32)
      return std::span<const std::uint32_t>(kQ5_0ScalarRowTiledM8Local32Spv);
    if (value.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64)
      return std::span<const std::uint32_t>(kQ5_0ScalarRowTiledM8Local64Spv);
    return kQ5_0GemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return kQ5_1GemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return kQ8_0GemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return kQ4_KGemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return kQ3_KGemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return kIQ4_NLGemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return kIQ4_XSGemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return kQ5_KGemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return kQ6_KGemmByM[index];
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return kMXFP4GemmByM[index];
  }
  throw std::invalid_argument("Q4.2 shader format is unsupported");
}

std::size_t
reduced_shader_index(VulkanActivationStorageImplementation implementation,
                     ComputationMode computation_mode) {
  std::size_t storage;
  switch (implementation) {
  case VulkanActivationStorageImplementation::Float16Storage:
    storage = 0;
    break;
  case VulkanActivationStorageImplementation::BFloat16Float32Fallback:
    storage = 1;
    break;
  case VulkanActivationStorageImplementation::BFloat16Native:
    storage = 2;
    break;
  case VulkanActivationStorageImplementation::Float32:
    throw std::invalid_argument("reduced Vulkan shader storage is Float32");
  default:
    throw std::invalid_argument("unknown reduced Vulkan shader storage");
  }
  return static_cast<std::size_t>(computation_mode) * 3 + storage;
}

template <class Uniform, class ToFloat32, class FromFloat32>
std::span<const std::uint32_t>
reduced_shader_words(const VulkanActivationKernelBinding &binding,
                     const Uniform &uniform, const ToFloat32 &to_float32,
                     const FromFloat32 &from_float32) {
  if (binding.input == VulkanActivationStorageImplementation::Float32) {
    if (binding.output == VulkanActivationStorageImplementation::Float32)
      throw std::invalid_argument("reduced Vulkan shader binding is Float32");
    return from_float32[reduced_shader_index(binding.output,
                                             binding.computation_mode)];
  }
  const auto index =
      reduced_shader_index(binding.input, binding.computation_mode);
  if (binding.output == VulkanActivationStorageImplementation::Float32)
    return to_float32[index];
  require(binding.output == binding.input,
          "quantized Vulkan shader would reconstruct reduced storage");
  return uniform[index];
}

// Selects the storage-specialized module through the common reduced-storage
// index without changing the optimized algorithm identity or geometry.
std::span<const std::uint32_t> optimized_q5_0_shader_words(
    const QuantizedVulkanCompleteMVariantIdentity &value,
    const VulkanActivationKernelBinding &binding) {
  switch (value.workgroup_geometry) {
  case QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64:
    return reduced_shader_words(binding, kDtype4bQ5_0_m1_uniform,
                                kDtype4bQ5_0_m1_to_f32,
                                kDtype4bQ5_0_m1_from_f32);
  case QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64:
    require(value.compiled_active_rows >= 2 && value.compiled_active_rows <= 32,
            "DTYPE4B row-tiled active M is invalid");
    return reduced_shader_words(
        binding, kDtype4bQ5_0_row_tiled_uniform[value.compiled_active_rows - 2],
        kDtype4bQ5_0_row_tiled_to_f32[value.compiled_active_rows - 2],
        kDtype4bQ5_0_row_tiled_from_f32[value.compiled_active_rows - 2]);
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile6Local32:
    return reduced_shader_words(binding, kDtype4bQ5_0_scalar_m6_uniform,
                                kDtype4bQ5_0_scalar_m6_to_f32,
                                kDtype4bQ5_0_scalar_m6_from_f32);
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local32:
    return reduced_shader_words(binding, kDtype4bQ5_0_scalar_m8_uniform,
                                kDtype4bQ5_0_scalar_m8_to_f32,
                                kDtype4bQ5_0_scalar_m8_from_f32);
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64:
    return reduced_shader_words(binding, kDtype4bQ5_0_scalar_m8_l64_uniform,
                                kDtype4bQ5_0_scalar_m8_l64_to_f32,
                                kDtype4bQ5_0_scalar_m8_l64_from_f32);
  default:
    throw std::invalid_argument(
        "DTYPE4B Q5_0 optimized workgroup geometry is unsupported");
  }
}

// Resolves the selected exact-M Q5_0 Correctness geometry to its compiled
// Float32 module; the registry has already checked the selected device's
// float controls, and preparation retains that same selection authority.
std::span<const std::uint32_t> optimized_q5_0_f32_correctness_shader_words(
    const QuantizedVulkanCompleteMVariantIdentity &value) {
  switch (value.workgroup_geometry) {
  case QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64:
    return kDtype5Q5_0_m1F32Correctness;
  case QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64:
    require(value.compiled_active_rows >= 2 && value.compiled_active_rows <= 32,
            "DTYPE5A row-tiled active M is invalid");
    return kDtype5Q5_0RowTiledF32Correctness[value.compiled_active_rows - 2];
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile6Local32:
    return kDtype5Q5_0_scalar_m6F32Correctness;
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local32:
    return kDtype5Q5_0_scalar_m8F32Correctness;
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64:
    return kDtype5Q5_0_scalar_m8_l64F32Correctness;
  default:
    throw std::invalid_argument(
        "DTYPE5A Q5_0 Correctness geometry is unsupported");
  }
}

std::span<const std::uint32_t>
shader_words(const QuantizedVulkanCompleteMVariantIdentity &value,
             const VulkanActivationKernelBinding &binding) {
  if (const auto *wide = packed_prefill_kernel(value.physical_format,
                                                value.workgroup_geometry)) {
    using Accumulator = QuantizedVulkanAccumulatorStorageKind;
    require(binding.computation_mode == ComputationMode::Performance &&
                (wide->uses_converted_input()
                     ? value.accumulator_storage == Accumulator::QuantizedInputInt16Float32
                     : (value.accumulator_storage == Accumulator::CooperativeMatrixFloat32 &&
                        binding.input == VulkanActivationStorageImplementation::Float32 &&
                        binding.output == VulkanActivationStorageImplementation::Float32)),
            "packed prefill storage is incompatible with the requested tile");
    const auto module = packed_prefill_shader(
        wide->kernel, static_cast<std::size_t>(binding.output));
    require(!module.empty(), "packed prefill shader module is missing");
    return module;
  }
  require(value.accumulator_storage !=
              QuantizedVulkanAccumulatorStorageKind::CooperativeMatrixFloat32,
          "unsupported packed prefill matrix format");
  if (value.accumulator_storage == QuantizedVulkanAccumulatorStorageKind::
                                       WorkgroupQuantizedInputInt16Float32) {
    require(value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
                value.workgroup_geometry ==
                    QuantizedVulkanWorkgroupGeometry::
                        Int16CooperativeRowTile8Column64Local256 &&
                binding.computation_mode == ComputationMode::Performance &&
                binding.input == VulkanActivationStorageImplementation::Float32,
            "direct-input cooperative INT16 shader identity is invalid");
    return kKvr1_7Q5DirectInputTiledGemmModules[static_cast<std::size_t>(
        binding.output)];
  }
  if (is_converted_input_accumulator(value.accumulator_storage)) {
    const auto tile =
        static_cast<std::size_t>(value.workgroup_geometry) -
        static_cast<std::size_t>(QuantizedVulkanWorkgroupGeometry::
                                     Q8ActBlockKRowTile8Column2Local32);
    require(binding.computation_mode == ComputationMode::Performance,
            "packed converted-input shader requires Performance mode");
    if (value.accumulator_storage ==
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32) {
      const bool matrix_local64 =
          value.workgroup_geometry == QuantizedVulkanWorkgroupGeometry::
                                          Int16CooperativeMatrixRowTile16Column64Local64;
      if (matrix_local64 ||
          value.workgroup_geometry == QuantizedVulkanWorkgroupGeometry::
                                          Int16CooperativeMatrixRowTile16Column64Local32) {
        const auto output = static_cast<std::size_t>(binding.output);
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ4_K)
          return (matrix_local64 ? kQ4_KInt16Matrix16x64Local64GemmModules
                                 : kQ4_KInt16Matrix16x64GemmModules)[output];
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_K)
          return (matrix_local64 ? kQ5_KInt16Matrix16x64Local64GemmModules
                                 : kQ5_KInt16Matrix16x64GemmModules)[output];
        require(matrix_local64 &&
                    value.physical_format ==
                        QuantizedVulkanKernelPhysicalFormat::GgufQ6_K,
                "cooperative matrix INT16 shader format is unsupported");
        return kQ6_KInt16Matrix16x64Local64GemmModules[output];
      }
      if (value.workgroup_geometry == QuantizedVulkanWorkgroupGeometry::
                                          Int16BlockKRowTile16Column2Local32) {
        constexpr std::array formats{
            QuantizedVulkanKernelPhysicalFormat::GgufQ4_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ6_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ3_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_0,
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_1,
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ8_0,
            QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL,
            QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS};
        const auto found =
            std::find(formats.begin(), formats.end(), value.physical_format);
        require(found != formats.end(),
                "row-sixteen INT16 shader format is unsupported");
        const auto format_index =
            static_cast<std::size_t>(found - formats.begin());
        return kInt16Row16GemmModules[format_index]
                                     [static_cast<std::size_t>(binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile4Column2Local32) {
        const auto output = static_cast<std::size_t>(binding.output);
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ4_K)
          return kQ4_KInt16Row4GemmModules[output];
        require(value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ5_K,
                "row-four INT16 shader format is unsupported");
        return kQ5_KInt16Row4GemmModules[output];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Q8ActBlockKRowTile1Column2Local128) {
        const auto format_index =
            value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ4_K
                ? std::size_t{0}
            : value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ6_K
                ? std::size_t{1}
            : value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ5_K
                ? std::size_t{2}
                : kM1V2Row1Local128GemmModules.size();
        require(format_index < kM1V2Row1Local128GemmModules.size(),
                "ordinary local-128 INT16 shader requires a compiled K format");
        return kM1V2Row1Local128GemmModules[format_index]
                                           [static_cast<std::size_t>(
                                               binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Q8ActBlockKRowTile1Column2Local64) {
        const auto format_index =
            value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ4_K
                ? std::size_t{0}
            : value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ6_K
                ? std::size_t{1}
                : kM1V2Row1Local64GemmModules.size();
        require(format_index < kM1V2Row1Local64GemmModules.size(),
                "ordinary local-64 INT16 shader requires Q4_K or Q6_K");
        return kM1V2Row1Local64GemmModules[format_index]
                                          [static_cast<std::size_t>(
                                              binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Q8ActBlockKRowTile1Column1Local32) {
        const auto format_index =
            value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ4_K
                ? std::size_t{0}
            : value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ6_K
                ? std::size_t{1}
                : kM1V2Row1Column1GemmModules.size();
        require(format_index < kM1V2Row1Column1GemmModules.size(),
                "ordinary column-one INT16 shader requires Q4_K or Q6_K");
        return kM1V2Row1Column1GemmModules[format_index]
                                            [static_cast<std::size_t>(
                                                binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Q8ActBlockKRowTile1Column2Local32) {
        constexpr std::array formats{
            QuantizedVulkanKernelPhysicalFormat::GgufQ4_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ6_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_0,
            QuantizedVulkanKernelPhysicalFormat::GgufQ8_0,
            QuantizedVulkanKernelPhysicalFormat::GgufQ4_0,
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_1,
            QuantizedVulkanKernelPhysicalFormat::GgufQ3_K,
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_K,
            QuantizedVulkanKernelPhysicalFormat::Mxfp4,
            QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL,
            QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS};
        const auto found = std::find(formats.begin(), formats.end(),
                                     value.physical_format);
        require(found != formats.end(),
                "ordinary row-one INT16 shader requires a compiled weight "
                "format");
        const auto format_index =
            static_cast<std::size_t>(found - formats.begin());
        return kM1V1Row1GemmModules[format_index]
                                      [static_cast<std::size_t>(binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Int16CooperativeRowTile24Column64Local256) {
        require(value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ5_0,
                "row-24 cooperative INT16 tile requires Q5_0 weights");
        return kKvr1_7Q5Row24TiledGemmModules[static_cast<std::size_t>(
            binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Int16CooperativeRowTile8Column64Local256) {
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_0)
          return kKvr1_7Q5LargeTiledGemmModules[static_cast<std::size_t>(
              binding.output)];
        require(value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ4_K,
                "large cooperative INT16 tile requires a compiled weight "
                "format");
        return kKvr1_7Q4_KLargeTiledGemmModules[static_cast<std::size_t>(
            binding.output)];
      }
      if (value.workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::
              Int16CooperativeRowTile8Column16Local64) {
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_0)
          return kKvr1_7Q5TiledGemmModules[static_cast<std::size_t>(
              binding.output)];
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ8_0)
          return kKvr1_7Q8TiledGemmModules[static_cast<std::size_t>(
              binding.output)];
        if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ4_K)
          return kKvr1_7Q4_KTiledGemmModules[static_cast<std::size_t>(
              binding.output)];
        require(value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ6_K,
                "cooperative INT16 tile requires a compiled weight format");
        return kKvr1_7Q6_KTiledGemmModules[static_cast<std::size_t>(
            binding.output)];
      }
      require(tile == 0, "block-32 INT16-input shader tile is not compiled");
      if (value.physical_format ==
          QuantizedVulkanKernelPhysicalFormat::GgufQ5_0)
        return kKvr1_3Q5GemmModules[static_cast<std::size_t>(binding.output)];
      constexpr std::array formats{
          QuantizedVulkanKernelPhysicalFormat::GgufQ8_0,
          QuantizedVulkanKernelPhysicalFormat::GgufQ4_0,
          QuantizedVulkanKernelPhysicalFormat::GgufQ5_1,
          QuantizedVulkanKernelPhysicalFormat::GgufQ6_K,
          QuantizedVulkanKernelPhysicalFormat::GgufQ4_K,
          QuantizedVulkanKernelPhysicalFormat::GgufQ5_K,
          QuantizedVulkanKernelPhysicalFormat::Mxfp4,
          QuantizedVulkanKernelPhysicalFormat::GgufQ3_K,
          QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL,
          QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS};
      const auto found = std::find(formats.begin(), formats.end(),
                                   value.physical_format);
      require(found != formats.end(),
              "block-32 INT16-input shader format is not compiled");
      return kKvr1_5GemmModules[static_cast<std::size_t>(found - formats.begin())]
                               [static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ8_0) {
      require(tile == 0, "Q8_0 int8-input tile is not compiled");
      return kQ8Ext1Q8_0GemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ4_0) {
      require(tile == 0, "Q4_0 int8-input tile is not compiled");
      return kQ8Ext2Q4_0GemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ5_1) {
      require(tile == 0, "Q5_1 int8-input tile is not compiled");
      return kQ8Ext3Q5_1GemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ6_K) {
      require(tile == 0, "Q6_K int8-input tile is not compiled");
      return kQ8Ext4Q6_KGemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ4_K) {
      require(tile == 0, "Q4_K int8-input tile is not compiled");
      return kQ8Ext5Q4_KGemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ3_K) {
      require(tile == 0, "Q3_K int8-input tile is not compiled");
      return kQ3_KInt8GemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format ==
        QuantizedVulkanKernelPhysicalFormat::GgufQ5_K) {
      require(tile == 0, "Q5_K int8-input tile is not compiled");
      return kQ8Ext7BQ5_KGemmModules[static_cast<std::size_t>(binding.output)];
    }
    if (value.physical_format == QuantizedVulkanKernelPhysicalFormat::Mxfp4) {
      require(tile == 0, "MXFP4 int8-input tile is not compiled");
      return kQ8Ext6Mxfp4GemmModules[static_cast<std::size_t>(binding.output)];
    }
    require(value.physical_format ==
                    QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
                tile < kQ8Act1Q5GemmModules.size(),
            "Q5_0 int8-input shader identity is inconsistent");
    return kQ8Act1Q5GemmModules[tile][static_cast<std::size_t>(binding.output)];
  }
  if (binding.input == VulkanActivationStorageImplementation::Float32 &&
      binding.output == VulkanActivationStorageImplementation::Float32) {
    if (binding.computation_mode == ComputationMode::Performance)
      return shader_words(value);
    if (value.physical_format ==
            QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
        value.accumulator_storage ==
            QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32)
      return optimized_q5_0_f32_correctness_shader_words(value);
    const auto correctness_rows = value.compiled_active_rows <= 4 ? 0u : 1u;
    switch (value.physical_format) {
    case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
      return value.row_capacity <= 4
                 ? std::span<const std::uint32_t>(kFourBitPaletteM4C1Spv)
                 : std::span<const std::uint32_t>(kFourBitPaletteM32C1Spv);
    case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
    case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
      break;
    case QuantizedVulkanKernelPhysicalFormat::GgufF16:
      return kDtype4F16F32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
      return kDtype4Q4_0F32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
      return kDtype4Q5_0F32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
      return kDtype4Q5_1F32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
      return kDtype4Q8_0F32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
      return kDtype4Q4_KF32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
      return kDtype4Q3_KF32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
      return kDtype4IQ4_NLF32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
      return kDtype4IQ4_XSF32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
      return kDtype4Q5_KF32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
      return kDtype4Q6_KF32Correctness[correctness_rows];
    case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
      return kDtype4MXFP4F32Correctness[correctness_rows];
    }
    throw std::invalid_argument(
        "DTYPE4 Float32 Correctness shader format is unsupported");
  }
  if (value.physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
      value.accumulator_storage ==
          QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32)
    return optimized_q5_0_shader_words(value, binding);
  switch (value.physical_format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette Vulkan production kernel is not connected");
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    return reduced_shader_words(binding, kDtype4F16uniform, kDtype4F16to_f32,
                                kDtype4F16from_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return reduced_shader_words(binding, kDtype4Q4_0uniform, kDtype4Q4_0to_f32,
                                kDtype4Q4_0from_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return reduced_shader_words(binding, kDtype4Q5_0uniform, kDtype4Q5_0to_f32,
                                kDtype4Q5_0from_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return reduced_shader_words(binding, kDtype4Q5_1uniform, kDtype4Q5_1to_f32,
                                kDtype4Q5_1from_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return reduced_shader_words(binding, kDtype4Q8_0uniform, kDtype4Q8_0to_f32,
                                kDtype4Q8_0from_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return reduced_shader_words(binding, kDtype4Q4_Kuniform, kDtype4Q4_Kto_f32,
                                kDtype4Q4_Kfrom_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return reduced_shader_words(binding, kDtype4Q3_Kuniform, kDtype4Q3_Kto_f32,
                                kDtype4Q3_Kfrom_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return reduced_shader_words(binding, kDtype4IQ4_NLuniform,
                                kDtype4IQ4_NLto_f32, kDtype4IQ4_NLfrom_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return reduced_shader_words(binding, kDtype4IQ4_XSuniform,
                                kDtype4IQ4_XSto_f32, kDtype4IQ4_XSfrom_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return reduced_shader_words(binding, kDtype4Q5_Kuniform, kDtype4Q5_Kto_f32,
                                kDtype4Q5_Kfrom_f32);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return reduced_shader_words(binding, kDtype4Q6_Kuniform, kDtype4Q6_Kto_f32,
                                kDtype4Q6_Kfrom_f32);
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return reduced_shader_words(binding, kDtype4MXFP4uniform,
                                kDtype4MXFP4to_f32, kDtype4MXFP4from_f32);
  }
  throw std::invalid_argument("DTYPE4 quantized shader format is unsupported");
}

// Selects the same compiled Q5_0 consumer arithmetic with one bounded
// test-only write of each integer block dot before Float32 rescaling.
std::span<const std::uint32_t> integer_partial_diagnostic_shader_words(
    const QuantizedVulkanCompleteMVariantIdentity &value,
    const VulkanActivationKernelBinding &binding) {
  if (value.accumulator_storage ==
      QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32) {
    require(
        value.physical_format ==
                QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
            value.workgroup_geometry == QuantizedVulkanWorkgroupGeometry::
                                            Q8ActBlockKRowTile8Column2Local32 &&
            binding.computation_mode == ComputationMode::Performance &&
            binding.input == VulkanActivationStorageImplementation::Float32 &&
            binding.output == VulkanActivationStorageImplementation::Float32,
        "KVR1.3 integer-partial shader identity is invalid");
    return kKvr1_3Q5GemmDiagnostic;
  }
  const auto tile =
      static_cast<std::size_t>(value.workgroup_geometry) -
      static_cast<std::size_t>(
          QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile8Column2Local32);
  require(
      value.physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
          value.accumulator_storage ==
              QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32 &&
          binding.computation_mode == ComputationMode::Performance &&
          binding.input == VulkanActivationStorageImplementation::Float32 &&
          binding.output == VulkanActivationStorageImplementation::Float32 &&
          tile < kKvr1_1Q5GemmModules.size(),
      "KVR1.1 integer-partial shader identity is invalid");
  return kKvr1_1Q5GemmModules[tile];
}

// Device-active routing deliberately uses one generic Float32 arithmetic
// module per packed format. It must not inherit an INT16 or tuned exact-M
// identity until those physical kernels consume the same device count.
std::span<const std::uint32_t>
device_active_row_shader_words(QuantizedVulkanKernelPhysicalFormat format,
                               const VulkanActivationKernelBinding &binding,
                               std::size_t base_descriptor_count) {
  require(binding.input == VulkanActivationStorageImplementation::Float32 &&
              binding.output ==
                  VulkanActivationStorageImplementation::Float32 &&
              base_descriptor_count >= 4 && base_descriptor_count <= 5,
          "device-active packed GEMM binding is invalid");
  const auto index = static_cast<std::size_t>(binding.computation_mode) * 2 +
                     (base_descriptor_count - 4);
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette Vulkan production kernel is not connected");
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    return kDeviceActiveF16[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return kDeviceActiveQ4_0[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return kDeviceActiveQ5_0[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return kDeviceActiveQ5_1[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return kDeviceActiveQ8_0[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return kDeviceActiveQ4_K[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return kDeviceActiveQ3_K[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return kDeviceActiveIQ4_NL[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return kDeviceActiveIQ4_XS[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return kDeviceActiveQ5_K[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return kDeviceActiveQ6_K[index];
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return kDeviceActiveMXFP4[index];
  }
  throw std::invalid_argument("device-active packed GEMM format is invalid");
}

VulkanKernelId
device_active_row_kernel_id(QuantizedVulkanKernelPhysicalFormat format) {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette Vulkan production kernel is not connected");
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    break;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    return VulkanKernelId::DeviceActiveF16Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return VulkanKernelId::DeviceActiveQ4_0Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return VulkanKernelId::DeviceActiveQ5_0Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return VulkanKernelId::DeviceActiveQ5_1Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return VulkanKernelId::DeviceActiveQ8_0Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return VulkanKernelId::DeviceActiveQ4_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return VulkanKernelId::DeviceActiveQ3_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return VulkanKernelId::DeviceActiveIQ4_NLGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return VulkanKernelId::DeviceActiveIQ4_XSGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return VulkanKernelId::DeviceActiveQ5_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return VulkanKernelId::DeviceActiveQ6_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return VulkanKernelId::DeviceActiveMxfp4Gemm;
  }
  throw std::invalid_argument("device-active packed GEMM format is invalid");
}

} // namespace

// This source-only predicate lets an architecture preserve its existing
// heterogeneous expert route without using exceptions as feature detection.
// Physical resident validation remains authoritative in atlas construction.
bool quantized_vulkan_grouped_expert_sources_compatible(
    std::span<const QuantizedVulkanSourceAuthority> sources) {
  if (sources.empty())
    return false;
  const auto payload_count = sources.front().payload_count();
  if (payload_count == 0 || payload_count > 2)
    return false;
  const bool palette = sources.front().format(0) ==
                       QuantizedVulkanPhysicalFormat::InternalFourBitPalette;
  const auto palette_layout = sources.front().four_bit_palette_layout();
  if (palette && (!palette_layout || palette_layout->first_row != 0 ||
                  palette_layout->owner_rows !=
                      sources.size() * sources.front().logical_n()))
    return false;
  for (const auto &source : sources) {
    if (source.payload_count() != payload_count ||
        source.logical_k() != sources.front().logical_k() ||
        source.logical_n() != sources.front().logical_n())
      return false;
    for (std::size_t payload = 0; payload < payload_count; ++payload)
      if (source.format(payload) != sources.front().format(payload) ||
          source.role(payload) != sources.front().role(payload) ||
          source.logical_payload_bytes(payload) !=
              sources.front().logical_payload_bytes(payload))
        return false;
  }
  if (palette)
    for (std::size_t expert = 0; expert < sources.size(); ++expert) {
      const auto layout = sources[expert].four_bit_palette_layout();
      if (!layout || layout->first_row !=
                         expert * sources.front().logical_n() ||
          layout->owner_rows != palette_layout->owner_rows ||
          layout->group_width != palette_layout->group_width ||
          layout->metadata_offset_bytes !=
              palette_layout->metadata_offset_bytes ||
          layout->palette_offset_bytes !=
              palette_layout->palette_offset_bytes ||
          sources[expert].payload_data(0) != sources.front().payload_data(0))
        return false;
    }
  return true;
}

QuantizedVulkanGroupedExpertAtlasOffsetPlan::
    QuantizedVulkanGroupedExpertAtlasOffsetPlan(std::size_t payloads,
                                                std::size_t sources,
                                                bool bias) {
  require(payloads && payloads <= 2 && sources,
          "grouped atlas offset inventory is invalid");
  entries_ = checked_multiply(payloads + static_cast<std::size_t>(bias),
                              sources, "grouped atlas offset count overflows");
  const auto extent = checked::try_narrow<std::int64_t>(entries_);
  if (!extent)
    throw std::overflow_error("grouped atlas offset descriptor overflows");
  descriptor_ = TensorDesc::u32({extent.value()});
}

std::vector<std::uint32_t>
QuantizedVulkanGroupedExpertAtlas::offset_table_words() const {
  const QuantizedVulkanGroupedExpertAtlasOffsetPlan plan(
      payload_count_, sources_.size(), has_bias());
  std::vector<std::uint32_t> words;
  words.reserve(plan.entries());
  for (std::size_t payload = 0; payload < payload_count_; ++payload)
    for (const auto offset : payload_offsets_[payload])
      words.push_back(checked_u32(
          offset, "grouped expert atlas offset exceeds shader range"));
  for (const auto offset : bias_offsets_)
    words.push_back(checked_u32(
        offset, "grouped expert atlas bias offset exceeds shader range"));
  return words;
}

QuantizedVulkanGroupedExpertAtlas make_quantized_vulkan_grouped_expert_atlas(
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::span<const QuantizedVulkanSourceAuthority> sources,
    std::span<const QuantizedVulkanResidentAuthority> residents,
    std::span<const VulkanBufferSlice> biases, std::size_t column_parts,
    std::optional<VulkanBufferSlice> offset_destination) {
  require(runtime && !sources.empty() && sources.size() == residents.size(),
          "grouped expert atlas inventory is invalid");
  require(biases.empty() || biases.size() == sources.size(),
          "grouped expert atlas bias inventory is invalid");
  require(column_parts && sources.size() % column_parts == 0,
          "grouped expert atlas column partition is invalid");
  require(quantized_vulkan_grouped_expert_sources_compatible(sources),
          "grouped expert atlas source inventory is incompatible");
  const auto payload_count = sources.front().payload_count();
  require(payload_count > 0 && payload_count <= 2,
          "grouped expert atlas payload count is invalid");

  QuantizedVulkanGroupedExpertAtlas result;
  result.sources_.assign(sources.begin(), sources.end());
  result.residents_.assign(residents.begin(), residents.end());
  result.payload_count_ = payload_count;
  result.logical_k_ = sources.front().logical_k();
  result.column_parts_ = column_parts;
  result.logical_n_ =
      checked_multiply(sources.front().logical_n(), column_parts,
                       "grouped expert atlas output width overflows");
  const auto semantic_revision = residents.front().pipeline_semantic_revision();
  require(semantic_revision != 0,
          "grouped expert atlas semantic revision is invalid");
  // Atlas offsets remain explicit uint32 byte fields; indexing mode does not
  // widen that separate shader ABI, even in a larger physical arena.
  const auto maximum_atlas_range = std::min<std::uint64_t>(
      runtime->capability_snapshot().single_storage_buffer_limit(),
      std::numeric_limits<std::uint32_t>::max());

  for (std::size_t payload = 0; payload < payload_count; ++payload) {
    const auto format = sources.front().format(payload);
    const auto role = sources.front().role(payload);
    const auto logical_bytes = sources.front().logical_payload_bytes(payload);
    const auto &first_buffer = residents.front().device_buffer(payload);
    const auto storage_identity = first_buffer.storage_identity();
    std::size_t range_begin = std::numeric_limits<std::size_t>::max();
    std::size_t range_end = 0;
    result.payload_offsets_[payload].reserve(sources.size());

    for (std::size_t expert = 0; expert < sources.size(); ++expert) {
      const auto &source = sources[expert];
      const auto &resident = residents[expert];
      require(source.payload_count() == payload_count &&
                  source.logical_k() == result.logical_k_ &&
                  source.logical_n() == sources.front().logical_n() &&
                  source.format(payload) == format &&
                  source.role(payload) == role &&
                  source.logical_payload_bytes(payload) == logical_bytes &&
                  resident.pipeline_semantic_revision() == semantic_revision &&
                  resident.authenticates(source, semantic_revision, *runtime) &&
                  resident.device_buffer(payload).runtime() == runtime &&
                  resident.device_buffer(payload).place() == runtime->place(),
              "grouped expert atlas member is incompatible");
      // Separate valid allocations cannot share one storage descriptor. This
      // limits the grouped representation, not the model's existing route.
      if (resident.device_buffer(payload).storage_identity() !=
          storage_identity)
        return {};
      const auto begin = resident.destination_offset(payload);
      const auto bytes = resident.physical_payload_bytes(payload);
      const auto end =
          checked_add(begin, bytes, "grouped expert atlas range overflows");
      require(bytes != 0 && end <= first_buffer.size(),
              "grouped expert atlas range is invalid");
      range_begin = std::min(range_begin, begin);
      range_end = std::max(range_end, end);
    }
    // Read-only expert rows may alias; logical choice identity is carried by
    // the offset table, not by exclusive ownership of the underlying bytes.
    const auto range_bytes = range_end - range_begin;
    if (range_bytes > maximum_atlas_range)
      return {};
    result.payload_ranges_[payload] = {runtime->place(), first_buffer,
                                       range_begin, range_bytes};
    for (const auto &resident : residents)
      result.payload_offsets_[payload].push_back(
          resident.destination_offset(payload) - range_begin);
  }

  // Bias rows follow the same immutable expert order as packed payloads. A
  // single descriptor range plus byte offsets lets the grouped shader choose
  // the exact row without a per-decode gather or descriptor rewrite.
  if (!biases.empty()) {
    const auto logical_bias_bytes =
        checked_multiply(sources.front().logical_n(), sizeof(float),
                         "grouped expert atlas bias row bytes overflow");
    const auto &first_buffer = biases.front().buffer;
    const auto storage_identity = first_buffer.storage_identity();
    std::size_t range_begin = std::numeric_limits<std::size_t>::max();
    std::size_t range_end = 0;
    for (const auto &bias : biases) {
      const auto end = checked_add(bias.offset_bytes, bias.size_bytes,
                                   "grouped expert atlas bias range overflows");
      require(
          bias.buffer.is_valid() && bias.place == runtime->place() &&
              bias.buffer.place() == runtime->place() &&
              bias.buffer.runtime() == runtime &&
              (bias.buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) &&
              bias.size_bytes == logical_bias_bytes &&
              bias.offset_bytes % alignof(float) == 0 &&
              end <= bias.buffer.size(),
          "grouped expert atlas bias member is incompatible");
      if (bias.buffer.storage_identity() != storage_identity)
        return {};
      range_begin = std::min(range_begin, bias.offset_bytes);
      range_end = std::max(range_end, end);
    }
    const auto range_bytes = range_end - range_begin;
    if (range_bytes > maximum_atlas_range)
      return {};
    result.bias_range_ = {runtime->place(), first_buffer, range_begin,
                          range_bytes};
    result.bias_offsets_.reserve(biases.size());
    for (const auto &bias : biases)
      result.bias_offsets_.push_back(bias.offset_bytes - range_begin);
  }

  // Freeze shader-width relative offsets once with the atlas rather than
  // synthesizing and uploading them for every routed decode. Payload arrays
  // are contiguous, so the shader receives one descriptor plus a per-payload
  // element index in its immutable push constants.
  const auto device_offsets = result.offset_table_words();
  const QuantizedVulkanGroupedExpertAtlasOffsetPlan offset_plan(
      payload_count, sources.size(), !biases.empty());
  const auto offset_bytes = offset_plan.bytes();
  if (offset_bytes > runtime->capability_snapshot().single_storage_buffer_limit())
    return {};
  if (offset_destination) {
    const auto &destination = *offset_destination;
    require(destination.buffer.is_valid() &&
                destination.buffer.runtime() == runtime &&
                destination.place == runtime->place() &&
                destination.size_bytes == offset_bytes &&
                destination.offset_bytes % alignof(std::uint32_t) == 0 &&
                destination.offset_bytes <= destination.buffer.size() &&
                offset_bytes <=
                    destination.buffer.size() - destination.offset_bytes &&
                (destination.buffer.usage() &
                 vk::BufferUsageFlagBits::eStorageBuffer) &&
                (destination.buffer.usage() &
                 vk::BufferUsageFlagBits::eTransferDst),
            "grouped atlas offset destination is invalid");
    result.device_offset_table_ = destination;
  } else {
    auto offset_buffer =
        runtime->create_buffer(offset_bytes,
                               vk::BufferUsageFlagBits::eStorageBuffer |
                                   vk::BufferUsageFlagBits::eTransferDst,
                               vk::MemoryPropertyFlagBits::eDeviceLocal);
    result.device_offset_table_ = {runtime->place(), std::move(offset_buffer),
                                   0, offset_bytes};
  }
  result.device_offset_table_.buffer.upload(
      device_offsets.data(), offset_bytes,
      result.device_offset_table_.offset_bytes);
  return result;
}

std::span<const std::uint32_t> select_quantized_vulkan_shader_module(
    const QuantizedVulkanCompleteMVariantIdentity &variant,
    const VulkanActivationKernelBinding &activation) {
  require(variant.computation_mode == activation.computation_mode &&
              variant.activation_storage ==
                  vulkan_activation_storage_mode(activation.input) &&
              variant.output_activation_storage ==
                  vulkan_activation_storage_mode(activation.output),
          "quantized Vulkan shader selection identity is inconsistent");
  return shader_words(variant, activation);
}

namespace {

std::span<const std::uint32_t>
grouped_expert_shader_words(QuantizedVulkanKernelPhysicalFormat format,
                            ComputationMode mode, bool int16, bool tiled,
                            bool shuffle,
                            VulkanActivationStorageImplementation storage) {
  require(mode == ComputationMode::Performance ||
              mode == ComputationMode::Correctness,
          "grouped expert computation mode is invalid");
  const auto index = storage == VulkanActivationStorageImplementation::Float32
                         ? (mode == ComputationMode::Correctness ? 1u : 0u)
                         : 1u + static_cast<unsigned>(storage);
  const auto select = [&](std::span<const std::uint32_t> floating,
                          std::span<const std::uint32_t> single_row,
                          std::span<const std::uint32_t> row8,
                          std::span<const std::uint32_t> row8_shuffle) {
    if (tiled)
      return shuffle ? row8_shuffle : row8;
    return int16 ? single_row : floating;
  };
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    require(storage == VulkanActivationStorageImplementation::Float32 &&
                !int16 && !tiled && !shuffle,
            "common palette grouped expert mode is unsupported");
    return mode == ComputationMode::Correctness
               ? std::span<const std::uint32_t>(kFourBitPaletteGroupedC1SpvFixed)
               : std::span<const std::uint32_t>(kFourBitPaletteGroupedC0SpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
    return kGroupedExpertF32Fixed[index];
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    return kGroupedExpertBF16Fixed[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    return kGroupedExpertF16Fixed[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return select(kGroupedExpertQ4_0Fixed[index],
                  kGroupedExpertInt16Q4_0SpvFixed,
                  kGroupedExpertInt16Row8Q4_0SpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ4_0SpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return select(kGroupedExpertQ5_0Fixed[index],
                  kGroupedExpertInt16Q5_0SpvFixed,
                  kGroupedExpertInt16Row8Q5_0SpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ5_0SpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return select(kGroupedExpertQ5_1Fixed[index],
                  kGroupedExpertInt16Q5_1SpvFixed,
                  kGroupedExpertInt16Row8Q5_1SpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ5_1SpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return select(kGroupedExpertQ8_0Fixed[index],
                  kGroupedExpertInt16Q8_0SpvFixed,
                  kGroupedExpertInt16Row8Q8_0SpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ8_0SpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return select(kGroupedExpertQ4_KFixed[index],
                  kGroupedExpertInt16Q4_KSpvFixed,
                  kGroupedExpertInt16Row8Q4_KSpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ4_KSpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return select(kGroupedExpertQ3_KFixed[index],
                  kGroupedExpertInt16Q3_KSpvFixed,
                  kGroupedExpertInt16Row8Q3_KSpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ3_KSpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return kGroupedExpertIQ4_NLFixed[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return kGroupedExpertIQ4_XSFixed[index];
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return select(kGroupedExpertQ5_KFixed[index],
                  kGroupedExpertInt16Q5_KSpvFixed,
                  kGroupedExpertInt16Row8Q5_KSpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ5_KSpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return select(kGroupedExpertQ6_KFixed[index],
                  kGroupedExpertInt16Q6_KSpvFixed,
                  kGroupedExpertInt16Row8Q6_KSpvFixed,
                  kGroupedExpertInt16Row8ShuffleQ6_KSpvFixed);
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return select(kGroupedExpertMXFP4Fixed[index],
                  kGroupedExpertInt16Mxfp4SpvFixed,
                  kGroupedExpertInt16Row8Mxfp4SpvFixed,
                  kGroupedExpertInt16Row8ShuffleMxfp4SpvFixed);
  }
  throw std::invalid_argument("grouped expert packed format is invalid");
}

VulkanKernelId
grouped_expert_kernel_id(QuantizedVulkanKernelPhysicalFormat format, bool int16) {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
    if (int16)
      throw std::invalid_argument(
          "common palette has no grouped INT16 consumer");
    return VulkanKernelId::GroupedExpertFourBitPaletteGemm;
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
    return VulkanKernelId::GroupedExpertFloat32Gemm;
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    return VulkanKernelId::GroupedExpertBf16Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
    return VulkanKernelId::GroupedExpertF16Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return int16 ? VulkanKernelId::GroupedExpertQ4_0Int16Gemm
                 : VulkanKernelId::GroupedExpertQ4_0Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return int16 ? VulkanKernelId::GroupedExpertQ5_0Int16Gemm
                 : VulkanKernelId::GroupedExpertQ5_0Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return int16 ? VulkanKernelId::GroupedExpertQ5_1Int16Gemm
                 : VulkanKernelId::GroupedExpertQ5_1Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return int16 ? VulkanKernelId::GroupedExpertQ8_0Int16Gemm
                 : VulkanKernelId::GroupedExpertQ8_0Gemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return int16 ? VulkanKernelId::GroupedExpertQ4_KInt16Gemm
                 : VulkanKernelId::GroupedExpertQ4_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return int16 ? VulkanKernelId::GroupedExpertQ3_KInt16Gemm
                 : VulkanKernelId::GroupedExpertQ3_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    if (int16)
      throw std::invalid_argument("IQ4_NL has no grouped INT16 consumer");
    return VulkanKernelId::GroupedExpertIQ4_NLGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    if (int16)
      throw std::invalid_argument("IQ4_XS has no grouped INT16 consumer");
    return VulkanKernelId::GroupedExpertIQ4_XSGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return int16 ? VulkanKernelId::GroupedExpertQ5_KInt16Gemm
                 : VulkanKernelId::GroupedExpertQ5_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return int16 ? VulkanKernelId::GroupedExpertQ6_KInt16Gemm
                 : VulkanKernelId::GroupedExpertQ6_KGemm;
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return int16 ? VulkanKernelId::GroupedExpertMxfp4Int16Gemm
                 : VulkanKernelId::GroupedExpertMxfp4Gemm;
  }
  throw std::invalid_argument("grouped expert packed format is invalid");
}

PhysicalMemoryKind physical_memory_kind(TensorMemoryKind kind) {
  switch (kind) {
  case TensorMemoryKind::HostPageable:
    return PhysicalMemoryKind::HostPageable;
  case TensorMemoryKind::HostPinned:
    return PhysicalMemoryKind::HostPinned;
  case TensorMemoryKind::GpuDeviceLocal:
    return PhysicalMemoryKind::DeviceLocal;
  case TensorMemoryKind::GpuHostVisible:
    return PhysicalMemoryKind::DeviceHostVisible;
  case TensorMemoryKind::GpuStaging:
    return PhysicalMemoryKind::DeviceStaging;
  }
  throw std::invalid_argument("Q4.2 tensor memory kind is invalid");
}

bool overlaps(std::uint64_t left_identity, std::size_t left_offset,
              std::size_t left_bytes, std::uint64_t right_identity,
              std::size_t right_offset, std::size_t right_bytes) noexcept {
  if (left_identity != right_identity)
    return false;
  if (left_offset <= right_offset)
    return right_offset - left_offset < left_bytes;
  return left_offset - right_offset < right_bytes;
}

enum class PhysicalAccessDomain { Host, VulkanBuffer };

struct PhysicalAccessRange {
  PhysicalAccessDomain domain = PhysicalAccessDomain::Host;
  std::uint64_t storage_identity = 0;
  std::size_t offset = 0;
  std::size_t bytes = 0;
  bool write = false;
  QuantizedVulkanPackedInputGeneration packed_input_generation;
  bool populates_packed_input = false;
};

// Allows only the exact producer-to-consumer range retained by one immutable
// packed-input generation; all unrelated write overlap remains conflicting.
bool conflicts(const PhysicalAccessRange &left,
               const PhysicalAccessRange &right) noexcept {
  if (left.domain != right.domain || (!left.write && !right.write) ||
      !overlaps(left.storage_identity, left.offset, left.bytes,
                right.storage_identity, right.offset, right.bytes))
    return false;
  const auto same_generation_range =
      left.packed_input_generation &&
      left.packed_input_generation == right.packed_input_generation &&
      left.storage_identity == right.storage_identity &&
      left.offset == right.offset && left.bytes == right.bytes;
  if (same_generation_range &&
      left.populates_packed_input != right.populates_packed_input)
    return false;
  return true;
}

PhysicalAccessRange physical_access(const TensorHandle &handle,
                                    std::size_t bytes, bool write,
                                    const char *message) {
  const auto &storage = handle.storage();
  if (storage->is_host_storage()) {
    const auto base =
        reinterpret_cast<std::uintptr_t>(std::as_const(*storage).host_ptr());
    const auto pointer_offset =
        checked::try_narrow<std::uintptr_t>(handle.offset_bytes());
    const auto physical_offset =
        pointer_offset ? checked::try_add(base, pointer_offset.value())
                       : checked::Result<std::uintptr_t>::failure();
    require(static_cast<bool>(physical_offset), message);
    return {PhysicalAccessDomain::Host, 0,
            static_cast<std::size_t>(physical_offset.value()), bytes, write};
  }
  require(storage->is_vulkan_storage(), message);
  const auto &buffer = storage->vulkan_buffer();
  require(buffer.is_valid() && buffer.storage_identity() != 0, message);
  return {PhysicalAccessDomain::VulkanBuffer, buffer.storage_identity(),
          storage->vulkan_descriptor_info(handle.offset_bytes(), bytes).offset,
          bytes, write};
}

TensorDType
activation_dtype(VulkanActivationStorageImplementation implementation) {
  switch (implementation) {
  case VulkanActivationStorageImplementation::Float32:
    return TensorDType::Float32;
  case VulkanActivationStorageImplementation::Float16Storage:
    return TensorDType::Float16;
  case VulkanActivationStorageImplementation::BFloat16Native:
  case VulkanActivationStorageImplementation::BFloat16Float32Fallback:
    return TensorDType::BFloat16;
  }
  throw std::invalid_argument("quantized Vulkan activation storage is invalid");
}

void validate_tensor(const TensorHandle &handle, std::size_t required_bytes,
                     TensorDType dtype, const char *message) {
  require(handle.is_valid() && handle.desc().dtype == dtype &&
              required_bytes != 0 &&
              handle.desc().byte_size >= required_bytes &&
              handle.accessible_size_bytes() >= required_bytes,
          message);
}

struct DeviceBinding {
  std::shared_ptr<TensorStorage> storage;
  VulkanDeviceBuffer buffer;
  vk::Buffer descriptor_buffer;
  std::uint64_t storage_identity = 0;
  std::size_t offset = 0;
  std::size_t bytes = 0;
};

struct DeviceUint32RangeBinding {
  DeviceBinding device;
  std::uint32_t element_offset = 0;
};

DeviceBinding bind_device(const TensorHandle &handle, std::size_t bytes,
                          const std::shared_ptr<VulkanRuntime> &runtime,
                          TensorDType dtype, const char *message) {
  validate_tensor(handle, bytes, dtype, message);
  const auto &storage = handle.storage();
  require(storage->is_vulkan_storage() && storage->place() == runtime->place(),
          message);
  const auto &buffer = storage->vulkan_buffer();
  const auto base = storage->vulkan_base_offset_bytes();
  const auto offset = checked_add(base, handle.offset_bytes(), message);
  require(buffer.is_valid() && buffer.runtime() == runtime &&
              (buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) &&
              offset <= static_cast<std::size_t>(buffer.size()) &&
              bytes <= static_cast<std::size_t>(buffer.size()) - offset,
          message);
  return {storage, buffer, buffer.buffer(), buffer.storage_identity(),
          offset,  bytes};
}

// Counts and selected expert IDs share one uint32 range binding. The
// logical slice may begin inside a shared arena, so the shader receives the
// descriptor-relative element offset rather than an absolute address.
DeviceUint32RangeBinding
bind_device_uint32_range(const VulkanBufferSlice &slice, std::size_t index,
                         const std::shared_ptr<VulkanRuntime> &runtime) {
  const auto alignment = std::max<std::size_t>(
      1, runtime->capability_snapshot().min_storage_buffer_offset_alignment);
  require(
      slice.buffer.is_valid() && slice.place == runtime->place() &&
          slice.buffer.place() == runtime->place() &&
          slice.buffer.runtime() == runtime &&
          (slice.buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) &&
          slice.offset_bytes % sizeof(std::uint32_t) == 0 &&
          slice.size_bytes != 0 &&
          slice.size_bytes % sizeof(std::uint32_t) == 0 &&
          index < slice.size_bytes / sizeof(std::uint32_t) &&
          slice.offset_bytes <= slice.buffer.size() &&
          slice.size_bytes <= slice.buffer.size() - slice.offset_bytes,
      "packed GEMM uint32 binding is invalid");
  const auto descriptor_offset =
      slice.offset_bytes - slice.offset_bytes % alignment;
  const auto relative_offset = slice.offset_bytes - descriptor_offset;
  const auto descriptor_bytes = checked_add(
      relative_offset, slice.size_bytes, "packed GEMM uint32 range overflows");
  require(descriptor_bytes <=
                  runtime->capability_snapshot().single_storage_buffer_limit() &&
              relative_offset % sizeof(std::uint32_t) == 0,
          "packed GEMM uint32 descriptor is invalid");
  const auto element_offset =
      checked_add(relative_offset / sizeof(std::uint32_t), index,
                  "packed GEMM uint32 offset overflows");
  return {
      {nullptr, slice.buffer, slice.buffer.buffer(),
       slice.buffer.storage_identity(), descriptor_offset, descriptor_bytes},
      checked_u32(element_offset, "packed GEMM uint32 offset exceeds shader")};
}

TensorHandle
full_activation_handle(const std::shared_ptr<TensorStorage> &storage,
                       std::size_t bytes, TensorDType dtype,
                       std::size_t element_bytes) {
  return TensorHandle(
      TensorDesc(dtype, {static_cast<std::int64_t>(bytes / element_bytes)}),
      storage, 0, bytes);
}

// Private device-local bridges borrow the GEMM command/fence; mapped bridges
// keep independent execution and publication at the transfer owner.
PreparedVulkanTransfer make_transfer(const TensorHandle &source,
                                     const TensorHandle &destination,
                                     std::size_t bytes,
                                     std::uint64_t operation_identity,
                                     const TensorHandle *staging = nullptr,
                                     PreparedVulkanPhysicalBinding binding =
                                         PreparedVulkanPhysicalBinding::CoveringCommandMember) {
  const bool h2d = source.storage()->is_host_storage();
  require(h2d != destination.storage()->is_host_storage(),
          "Q4.2 transfer must cross the host/device bridge");
  const auto &device = h2d ? destination : source;
  PreparedVulkanTransferRequest request;
  request.bridge.contract = {
      h2d ? PhysicalBridgeKind::HostToDevice : PhysicalBridgeKind::DeviceToHost,
      h2d ? ServingExecutionDomain::Cpu : ServingExecutionDomain::Device,
      h2d ? source.place() : device.place(),
      physical_memory_kind(h2d ? source.memory_kind() : device.memory_kind()),
      h2d ? ServingExecutionDomain::Device : ServingExecutionDomain::Cpu,
      h2d ? device.place() : destination.place(),
      physical_memory_kind(h2d ? device.memory_kind()
                               : destination.memory_kind())};
  request.bridge.source = make_exact_physical_storage_range(source, 0, bytes);
  request.bridge.destination =
      make_exact_physical_storage_range(destination, 0, bytes);
  request.source_storage = source.storage();
  request.destination_storage = destination.storage();
  request.semantic_identity = kTransferSemanticIdentity;
  request.operation_identity = operation_identity;
  if (staging) {
    validate_tensor(*staging, bytes, staging->desc().dtype,
                    "Q4.2 transfer staging slice is invalid");
    require(staging->desc().byte_size == bytes &&
                staging->memory_kind() == TensorMemoryKind::GpuStaging,
            "Q4.2 transfer staging slice is invalid");
    request.staging_storage = staging->storage();
    request.staging_offset_bytes = staging->offset_bytes();
  }
  if (device.memory_kind() == TensorMemoryKind::GpuDeviceLocal)
    request.physical_binding = binding;
  return PreparedVulkanTransfer::prepare(std::move(request));
}

struct PushConstants {
  std::uint32_t m;
  std::uint32_t k;
  std::uint32_t n;
  std::uint32_t n_begin;
  std::uint32_t n_end;
  std::uint32_t input_row_stride_elements;
  std::uint32_t weight_row_stride_bytes;
  std::uint32_t output_row_stride_elements;
  std::uint32_t has_bias;
  std::uint32_t logical_weight_bytes;
  std::uint32_t scale_row_stride_bytes;
  std::uint32_t logical_scale_bytes;
};

static_assert(sizeof(PushConstants) == 48);

struct FixedProjectionPushConstants {
  PushConstants gemm;
  vk::DeviceAddress argument_address;
  vk::DeviceAddress weight_address;
  vk::DeviceAddress bias_address;
  vk::DeviceAddress scale_address;
};
static_assert(sizeof(FixedProjectionPushConstants) == 80);

struct FixedConversionPushConstants {
  QuantizedVulkanConversionPushConstants conversion;
  vk::DeviceAddress argument_address;
};
static_assert(sizeof(FixedConversionPushConstants) == 32);

struct GroupedExpertPushConstants {
  PushConstants gemm;
  std::uint32_t route_offset;
  std::uint32_t block_offset;
  std::uint32_t scale_offset;
  std::uint32_t bias_offset;
  std::uint32_t choice_count;
  std::uint32_t active_expert_count;
  std::uint32_t expert_count;
  std::uint32_t column_parts;
  std::uint32_t block_range_bytes;
  std::uint32_t scale_range_bytes;
  std::uint32_t output_column_offset;
  std::uint32_t input_offset;
  std::uint32_t output_offset;
  std::uint32_t map_offset;
};

static_assert(sizeof(GroupedExpertPushConstants) == 104);

struct FixedGroupedExpertPushConstants {
  GroupedExpertPushConstants grouped;
  vk::DeviceAddress argument_address;
};
static_assert(sizeof(FixedGroupedExpertPushConstants) == 112);

struct ReservationGuard {
  std::shared_ptr<QuantizedVulkanGemmAuthority::State> state;
  QuantizedVulkanGemmLimits demand;
  std::size_t output_slot = 0;
  bool active = true;
  ~ReservationGuard();
};

} // namespace

QuantizedVulkanTransientDevicePlan::QuantizedVulkanTransientDevicePlan(
    std::size_t input_bytes, std::size_t converted_bytes,
    std::size_t bias_bytes, std::size_t output_bytes) noexcept
    : entries_{{
          {input_bytes, vk::BufferUsageFlagBits::eStorageBuffer |
                            vk::BufferUsageFlagBits::eTransferDst},
          {converted_bytes, vk::BufferUsageFlagBits::eStorageBuffer},
          {bias_bytes, vk::BufferUsageFlagBits::eStorageBuffer |
                           vk::BufferUsageFlagBits::eTransferDst},
          {output_bytes, vk::BufferUsageFlagBits::eStorageBuffer |
                             vk::BufferUsageFlagBits::eTransferSrc |
                             vk::BufferUsageFlagBits::eTransferDst},
      }} {}

QuantizedVulkanTransientDevicePlan
QuantizedVulkanTransientDevicePlan::host_bridge(
    std::size_t rows, std::size_t k, std::size_t n,
    VulkanActivationKernelBinding activation, bool bias,
    std::size_t converted_bytes) {
  const auto input_bytes = checked_multiply(
      checked_multiply(rows, k, "Q4.2 host input extent overflow"),
      activation.input_element_bytes, "Q4.2 host input byte extent overflow");
  const auto output_bytes = checked_multiply(
      checked_multiply(rows, n, "Q4.2 host output extent overflow"),
      activation.output_element_bytes, "Q4.2 host output byte extent overflow");
  return {input_bytes, converted_bytes,
          bias ? checked_multiply(n, sizeof(float),
                                  "Q4.2 host bias byte extent overflow")
               : 0,
          output_bytes};
}

std::size_t
QuantizedVulkanTransientDevicePlan::bytes(Role role) const noexcept {
  return entries_[static_cast<std::size_t>(role)].bytes;
}

std::size_t QuantizedVulkanTransientDevicePlan::payload_bytes() const {
  std::size_t total = 0;
  for (const auto &resource : entries_)
    total = checked_add(total, resource.bytes,
                        "Q4.2 transient device capacity overflow");
  return total;
}

std::size_t QuantizedVulkanTransientDevicePlan::selected_device_heap_bytes(
    const VulkanRuntime &runtime) const {
  std::size_t total = 0;
  for (const auto &resource : entries_) {
    if (!resource.bytes)
      continue;
    const auto requirement = runtime.buffer_allocation_requirement(
        resource.bytes, resource.usage,
        vk::MemoryPropertyFlagBits::eDeviceLocal);
    if (requirement.heap_index != runtime.selected_device_local_heap_index())
      continue;
    const auto bytes = checked::try_narrow<std::size_t>(requirement.bytes);
    if (!bytes)
      throw std::overflow_error("Q4.2 transient heap charge overflow");
    total = checked_add(total, bytes.value(),
                        "Q4.2 transient heap charge overflow");
  }
  return total;
}

std::shared_ptr<TensorStorage> QuantizedVulkanTransientDevicePlan::allocate(
    const std::shared_ptr<VulkanRuntime> &runtime, Role role,
    VulkanInitializedBufferPool *initialized) const {
  const auto &resource = entries_[static_cast<std::size_t>(role)];
  if (!resource.bytes)
    throw std::logic_error("Q4.2 unselected transient resource allocation");
  if (initialized) {
    const auto alignment = std::max<std::size_t>(
        256,
        runtime->capability_snapshot().min_storage_buffer_offset_alignment);
    auto lease = initialized->try_acquire(static_cast<std::size_t>(role),
                                          resource.bytes, alignment);
    if (!lease) {
      const auto state = initialized->snapshot();
      const auto role_state = initialized->snapshot(static_cast<std::size_t>(role));
      throw std::length_error(
          "initialized packed GEMM range is exhausted: role=" +
          std::to_string(static_cast<std::size_t>(role)) +
          " bytes=" + std::to_string(resource.bytes) +
          " used=" + std::to_string(state.used_bytes) +
          " free=" + std::to_string(state.free_bytes) +
          " runtime=" + std::to_string(runtime->runtime_identity()) +
          " role_used=" + std::to_string(role_state.used_bytes) +
          " role_reserved=" + std::to_string(role_state.reserved_bytes) +
          " role_free=" + std::to_string(role_state.free_bytes) +
          " role_live_ranges=" + std::to_string(role_state.live_ranges));
    }
    return TensorStorage::make_vulkan(
        runtime->place(), TensorMemoryKind::GpuDeviceLocal, std::move(*lease));
  }
  return TensorStorage::make_vulkan(
      runtime->place(), TensorMemoryKind::GpuDeviceLocal,
      runtime->create_buffer(resource.bytes, resource.usage,
                             vk::MemoryPropertyFlagBits::eDeviceLocal));
}

QuantizedVulkanHostTransferPlan::QuantizedVulkanHostTransferPlan(
    std::size_t input_bytes, std::size_t bias_bytes, std::size_t output_bytes,
    bool initialize_output, TensorMemoryKind input_kind,
    bool supplied_input_staging, TensorMemoryKind output_kind,
    bool supplied_output_staging) noexcept {
  const auto input_staging = PreparedVulkanTransfer::requires_private_staging(
      input_kind, supplied_input_staging);
  const auto output_staging = PreparedVulkanTransfer::requires_private_staging(
      output_kind, supplied_output_staging);
  entries_ = {{{input_bytes, input_staging},
               {bias_bytes, true},
               {initialize_output ? output_bytes : 0, output_staging},
               {output_bytes, output_staging}}};
}

std::size_t QuantizedVulkanHostTransferPlan::transfer_count() const noexcept {
  return std::count_if(entries_.begin(), entries_.end(),
                       [](const auto &entry) { return entry.bytes != 0; });
}

std::size_t QuantizedVulkanHostTransferPlan::bytes(Role role) const noexcept {
  return entries_[static_cast<std::size_t>(role)].bytes;
}

std::size_t
QuantizedVulkanHostTransferPlan::private_staging_payload_bytes() const {
  std::size_t total = 0;
  for (const auto &entry : entries_)
    if (entry.private_staging)
      total = checked_add(total, entry.bytes,
                          "Q4.2 transfer staging capacity overflow");
  return total;
}

std::size_t QuantizedVulkanHostTransferPlan::selected_device_heap_staging_bytes(
    const VulkanRuntime &runtime) const {
  std::size_t total = 0;
  for (std::size_t index = 0; index < entries_.size(); ++index) {
    const auto &entry = entries_[index];
    if (!entry.bytes || !entry.private_staging)
      continue;
    const auto requirement =
        PreparedVulkanTransfer::staging_allocation_requirement(
            runtime, entry.bytes,
            index != static_cast<std::size_t>(Role::Output));
    if (requirement.heap_index != runtime.selected_device_local_heap_index())
      continue;
    const auto bytes = checked::try_narrow<std::size_t>(requirement.bytes);
    if (!bytes)
      throw std::overflow_error("Q4.2 transfer staging heap charge overflow");
    total = checked_add(total, bytes.value(),
                        "Q4.2 transfer staging heap charge overflow");
  }
  return total;
}

PreparedVulkanTransfer QuantizedVulkanHostTransferPlan::prepare(
    Role role, const TensorHandle &source, const TensorHandle &destination,
    std::uint64_t operation_identity, const TensorHandle *staging) const {
  const auto size = bytes(role);
  if (!size)
    throw std::logic_error("Q4.2 unselected host transfer preparation");
  const auto host_to_device = role != Role::Output;
  const auto &device = host_to_device ? destination : source;
  if (source.storage()->is_host_storage() != host_to_device ||
      (!staging &&
       PreparedVulkanTransfer::requires_private_staging(device.memory_kind(),
                                                        false) !=
           entries_[static_cast<std::size_t>(role)].private_staging))
    throw std::invalid_argument(
        "Q4.2 transfer binding differs from its resource plan");
  return make_transfer(source, destination, size, operation_identity, staging);
}

namespace {

class Int16ConversionExtents final {
public:
  const std::size_t input_bytes, output_bytes;
  const ConvertedInputPlan plan;
};

Int16ConversionExtents validate_int16_conversion_operands(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &input, const VulkanBufferSlice &converted,
    std::size_t rows, std::size_t k, std::size_t input_row_stride_elements) {
  require(runtime && input.buffer.is_valid() && converted.buffer.is_valid() &&
              rows != 0 && k != 0 && input_row_stride_elements >= k,
          "INT16 input conversion geometry is invalid");
  const auto layout = quantized_vulkan_int16_input_scratch_layout(rows, k);
  const auto input_elements =
      checked_add(checked_multiply(rows - 1, input_row_stride_elements,
                                   "INT16 conversion input extent overflows"),
                  k, "INT16 conversion input extent overflows");
  const auto input_bytes = checked_multiply(
      input_elements, sizeof(float), "INT16 conversion input bytes overflow");
  // BDA removes descriptor alignment, but both shader ports still access
  // complete 32-bit words and must retain their element alignment.
  require(input.offset_bytes % sizeof(float) == 0 &&
              converted.offset_bytes % sizeof(std::uint32_t) == 0 &&
              input.size_bytes >= input_bytes &&
              converted.size_bytes >= layout.bytes &&
              !overlaps(input.buffer.storage_identity(), input.offset_bytes,
                        input_bytes, converted.buffer.storage_identity(),
                        converted.offset_bytes, layout.bytes),
          "INT16 conversion ranges are invalid or overlap");
  const auto plan = plan_converted_input(
      *runtime, rows, k, input_row_stride_elements, layout, false);
  return {input_bytes, layout.bytes, plan};
}

class Int16ConversionInvocationOperation final
    : public VulkanInvocationOperation {
public:
  Int16ConversionInvocationOperation(std::shared_ptr<VulkanRuntime> runtime,
                                     std::size_t rows, std::size_t k,
                                     std::size_t stride,
                                     Int16ConversionExtents extents)
      : VulkanInvocationOperation(std::move(runtime),
                                  {extents.input_bytes, extents.output_bytes},
                                  {sizeof(float), sizeof(std::uint32_t)}, {1}),
        rows_(rows), k_(k), stride_(stride) {}

private:
  void validate_operands(
      std::span<const VulkanBufferSlice> operands) const override {
    (void)validate_int16_conversion_operands(runtime(), operands[0],
                                             operands[1], rows_, k_, stride_);
  }
  const std::size_t rows_, k_, stride_;
};

} // namespace

// The same quality-qualified converter is shared by ordinary and routed
// consumers. Caller-owned scratch must be disjoint from its source generation.
PreparedSingleGpuFloat32Dispatch
prepare_quantized_vulkan_int16_input_conversion(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &input, const VulkanBufferSlice &converted,
    std::size_t rows, std::size_t k, std::size_t input_row_stride_elements,
    VulkanDispatchCorrelation correlation,
    const VulkanBufferSlice *invocation_arguments,
    std::optional<VulkanBufferSlice> invocation_root) {
  const auto extents = validate_int16_conversion_operands(
      runtime, input, converted, rows, k, input_row_stride_elements);
  const auto input_bytes = extents.input_bytes;
  const auto output_bytes = extents.output_bytes;
  const auto &plan = extents.plan;
  auto current_input = input;
  current_input.size_bytes = input_bytes;
  auto current_output = converted;
  current_output.size_bytes = output_bytes;
  const std::array operands{
      VulkanInvocationOperand{current_input, sizeof(float), {}},
      VulkanInvocationOperand{current_output, sizeof(std::uint32_t), {}}};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, operands,
        static_cast<VulkanComputePipelineVariant>(0x100),
        kKvr1_3ConvertStandaloneFixedModules[0],
        offsetof(FixedConversionPushConstants, argument_address), invocation_root});
  const FixedConversionPushConstants fixed_push{plan.push, 0};
  // Direct calls need no frame allocation: the existing push payload carries
  // both complete pointers. Frame calls retain their established ABI.
  struct DirectPush {
    QuantizedVulkanConversionPushConstants conversion;
    vk::DeviceAddress input, output;
  } direct_push{plan.push,
                input.buffer.device_address() + input.offset_bytes,
                converted.buffer.device_address() + converted.offset_bytes};
  static_assert(sizeof(DirectPush) == 40);
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {input};
  observation.outputs = {converted};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime,
       std::span<const std::uint32_t>(kKvr1_3ConvertDirectSpv),
       {input, converted},
       invocation_arguments ? std::as_bytes(std::span(&fixed_push, 1))
                            : std::as_bytes(std::span(&direct_push, 1)),
       converted_input_kernel_id(
           QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32),
       {plan.groups, 1, 1},
       correlation,
       {rows, k, 0, input_bytes, 0, output_bytes, 0},
       VulkanComputePipelineVariant::FixedDirectActivationBegin,
       std::move(observation)},
      invocation ? &*invocation : nullptr);
}

RetainedSingleGpuFloat32Program
prepare_retained_quantized_vulkan_int16_input_conversion(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &input, const VulkanBufferSlice &converted,
    std::size_t rows, std::size_t k, std::size_t input_row_stride_elements,
    const VulkanBufferSlice &argument_bank,
    VulkanDispatchCorrelation correlation) {
  const auto extents = validate_int16_conversion_operands(
      runtime, input, converted, rows, k, input_row_stride_elements);
  auto operation = std::make_shared<const Int16ConversionInvocationOperation>(
      runtime, rows, k, input_row_stride_elements, extents);
  auto prepared = prepare_quantized_vulkan_int16_input_conversion(
      runtime, input, converted, rows, k, input_row_stride_elements,
      correlation, &argument_bank);
  return RetainedSingleGpuFloat32Program::retain(
      std::move(prepared), argument_bank, std::move(operation));
}

namespace {

class ExpertRowMapExtents final {
public:
  const std::size_t input_bytes, output_bytes;
};

ExpertRowMapExtents
validate_expert_row_map_operands(const std::shared_ptr<VulkanRuntime> &runtime,
                                 const VulkanBufferSlice &selected_experts,
                                 const VulkanBufferSlice &row_map,
                                 std::size_t choices, std::size_t experts) {
  const auto layout = quantized_vulkan_expert_row_map_layout(choices);
  const auto route_bytes = checked_multiply(choices, sizeof(std::uint32_t),
                                            "expert route bytes overflow");
  require(runtime && experts && selected_experts.buffer.is_valid() &&
              row_map.buffer.is_valid() &&
              selected_experts.place == runtime->place() &&
              row_map.place == runtime->place() &&
              selected_experts.buffer.runtime() == runtime &&
              row_map.buffer.runtime() == runtime &&
              selected_experts.offset_bytes % sizeof(std::uint32_t) == 0 &&
              row_map.offset_bytes % sizeof(std::uint32_t) == 0 &&
              selected_experts.size_bytes >= route_bytes &&
              row_map.size_bytes >= layout.bytes &&
              !overlaps(selected_experts.buffer.storage_identity(),
                        selected_experts.offset_bytes, route_bytes,
                        row_map.buffer.storage_identity(), row_map.offset_bytes,
                        layout.bytes),
          "expert row map ranges are invalid or overlap");
  (void)checked_u32(experts, "expert count exceeds shader range");
  return {route_bytes, layout.bytes};
}

class ExpertRowMapInvocationOperation final : public VulkanInvocationOperation {
public:
  ExpertRowMapInvocationOperation(std::shared_ptr<VulkanRuntime> runtime,
                                  std::size_t choices, std::size_t experts,
                                  ExpertRowMapExtents extents)
      : VulkanInvocationOperation(
            std::move(runtime), {extents.input_bytes, extents.output_bytes},
            {sizeof(std::uint32_t), sizeof(std::uint32_t)}, {1}),
        choices_(choices), experts_(experts) {}

private:
  void validate_operands(
      std::span<const VulkanBufferSlice> operands) const override {
    (void)validate_expert_row_map_operands(runtime(), operands[0], operands[1],
                                           choices_, experts_);
  }
  const std::size_t choices_, experts_;
};

} // namespace

PreparedSingleGpuFloat32Dispatch prepare_quantized_vulkan_expert_row_map(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanBufferSlice selected_experts, VulkanBufferSlice row_map,
    std::size_t choices, std::size_t experts,
    VulkanDispatchCorrelation correlation,
    const VulkanBufferSlice *invocation_arguments,
    std::optional<VulkanBufferSlice> invocation_root) {
  const auto extents = validate_expert_row_map_operands(
      runtime, selected_experts, row_map, choices, experts);
  const auto route_bytes = extents.input_bytes;
  const auto map_bytes = extents.output_bytes;
  selected_experts.size_bytes = route_bytes;
  row_map.size_bytes = map_bytes;
  const std::array push{
      checked_u32(choices, "expert choice count exceeds shader range"),
      checked_u32(experts, "expert count exceeds shader range"),
      0u,
      0u,
      0u,
      0u};
  const std::array operands{
      VulkanInvocationOperand{selected_experts, sizeof(std::uint32_t), {}},
      VulkanInvocationOperand{row_map, sizeof(std::uint32_t), {}}};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, operands,
        static_cast<VulkanComputePipelineVariant>(0x100), kExpertRowMapFixedSpv,
        4 * sizeof(std::uint32_t), invocation_root});
  // Direct callers pass both pointers without allocating an invocation frame.
  struct DirectPush {
    std::array<std::uint32_t, 4> geometry;
    vk::DeviceAddress input, output;
  } direct_push{{push[0], push[1], 0, 0},
                selected_experts.buffer.device_address() + selected_experts.offset_bytes,
                row_map.buffer.device_address() + row_map.offset_bytes};
  static_assert(sizeof(DirectPush) == 32);
  SingleGpuFloat32DispatchObservation observation;
  observation.kernel = VulkanKernelId::ExpertRowMap;
  observation.inputs = {selected_experts};
  observation.outputs = {row_map};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime,
       kExpertRowMapSpv,
       {selected_experts, row_map},
       invocation_arguments ? std::as_bytes(std::span(push))
                            : std::as_bytes(std::span(&direct_push, 1)),
       VulkanKernelId::ExpertRowMap,
       {checked_u32((choices + 63) / 64, "expert map groups overflow"), 1, 1},
       correlation,
       {choices, 0, 0, route_bytes, 0, map_bytes, 0},
       VulkanComputePipelineVariant::FixedDirectActivationBegin,
       std::move(observation)},
      invocation ? &*invocation : nullptr);
}

RetainedSingleGpuFloat32Program
prepare_retained_quantized_vulkan_expert_row_map(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanBufferSlice selected_experts, VulkanBufferSlice row_map,
    std::size_t choices, std::size_t experts,
    const VulkanBufferSlice &argument_bank,
    VulkanDispatchCorrelation correlation) {
  const auto extents = validate_expert_row_map_operands(
      runtime, selected_experts, row_map, choices, experts);
  auto operation = std::make_shared<const ExpertRowMapInvocationOperation>(
      runtime, choices, experts, extents);
  auto prepared = prepare_quantized_vulkan_expert_row_map(
      runtime, selected_experts, row_map, choices, experts, correlation,
      &argument_bank);
  return RetainedSingleGpuFloat32Program::retain(
      std::move(prepared), argument_bank, std::move(operation));
}

// The shader checks actual participation before using the register tree.
// Unsupported instruction sets/sizes keep the workgroup-only module.
bool supports_quantized_vulkan_grouped_subgroup_reduction(
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  return capability.api_version >= VK_API_VERSION_1_1 && capability.subgroup &&
         capability.subgroup_shuffle_relative && capability.subgroup_size == 32;
}

bool supports_quantized_vulkan_grouped_int16(
    const VulkanRuntime &runtime,
    const QuantizedVulkanGroupedExpertAtlas &atlas, ComputationMode mode) {
  if (!atlas)
    return false;
  const auto format =
      quantized_vulkan_kernel_physical_format(atlas.sources().front());
  // The IQ4 grouped shaders consume floating activations; no IQ4 INT16
  // shader or corresponding kernel identity exists yet. Keep this selection
  // consistent with grouped_expert_kernel_id and shader_words.
  if (format == QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL ||
      format == QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS ||
      format == QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette)
    return false;
  return mode == ComputationMode::Performance &&
         runtime.capability_snapshot().integer_dot &&
         !is_quantized_vulkan_scalar_format(format);
}

namespace {

class GroupedExpertInvocationPlan final {
public:
  const FormatGeometry geometry;
  const QuantizedVulkanKernelPhysicalFormat format;
  const QuantizedVulkanInputScratchLayout converted_layout;
  const std::size_t expert_count;
  const std::size_t choice_count;
  const std::size_t k;
  const std::size_t n;
  const std::size_t weight_row_bytes;
  const std::size_t logical_weight_bytes;
  const std::size_t scale_row_bytes;
  const std::size_t logical_scale_bytes;
  const std::size_t input_bytes;
  const std::size_t output_bytes;
  const std::size_t route_bytes;
  const std::size_t input_stride;
  const std::size_t groups_x;
  const bool int16;
  const bool tiled;
  const bool shuffle;
};

GroupedExpertInvocationPlan validate_grouped_expert_operands(
    const QuantizedVulkanGroupedExpertGemmSpec &spec) {
  require(spec.runtime && spec.atlas && *spec.atlas,
          "grouped expert GEMM authority is invalid");
  const auto &atlas = *spec.atlas;
  const bool int16 = spec.converted_input.has_value();
  const auto &gemm_input = int16 ? *spec.converted_input : spec.input;
  require(gemm_input.buffer.is_valid() &&
              spec.selected_experts.buffer.is_valid() &&
              spec.output.buffer.is_valid() &&
              gemm_input.place == spec.runtime->place() &&
              spec.selected_experts.place == spec.runtime->place() &&
              spec.output.place == spec.runtime->place() &&
              gemm_input.buffer.runtime() == spec.runtime &&
              spec.selected_experts.buffer.runtime() == spec.runtime &&
              spec.output.buffer.runtime() == spec.runtime,
          "grouped expert GEMM buffer authority is invalid");
  const auto expert_count = atlas.expert_count();
  const auto choice_count =
      checked_multiply(spec.rows, spec.active_expert_count,
                       "grouped expert GEMM choice count overflows");
  const auto k = atlas.logical_k();
  const auto n = atlas.logical_n();
  const auto output_columns = checked_add(
      spec.output_column_offset_elements, n,
      "grouped expert GEMM output columns overflow");
  require(
      spec.rows != 0 && spec.active_expert_count != 0 &&
          spec.active_expert_count <= expert_count && k != 0 && n != 0 &&
          spec.input_row_stride_elements >= k &&
          spec.output_row_stride_elements >= output_columns &&
          spec.activation.input == spec.activation.output &&
          static_cast<unsigned>(spec.activation.input) <= 3 &&
          spec.activation.input_element_bytes ==
              (spec.activation.input ==
                       VulkanActivationStorageImplementation::Float32
                   ? sizeof(float)
                   : sizeof(std::uint16_t)) &&
          spec.activation.output_element_bytes ==
              spec.activation.input_element_bytes &&
          (spec.activation.input ==
               VulkanActivationStorageImplementation::Float32 ||
           spec.activation.computation_mode == ComputationMode::Performance),
      "grouped expert GEMM geometry is invalid");

  const auto format =
      quantized_vulkan_kernel_physical_format(atlas.sources().front());
  const auto palette_layout = atlas.sources().front().four_bit_palette_layout();
  const auto geometry = format_geometry(format, palette_layout);
  require(atlas.payload_count() == geometry.descriptor_count - 3,
          "grouped expert GEMM payload inventory is invalid");
  const auto blocks_per_row =
      k / geometry.block_values +
      static_cast<std::size_t>(k % geometry.block_values != 0);
  const auto weight_row_bytes =
      checked_multiply(blocks_per_row, geometry.block_bytes,
                       "grouped expert GEMM weight row overflows");
  const auto logical_weight_bytes = checked_multiply(
      atlas.sources().front().logical_payload_bytes(0), atlas.column_parts(),
      "grouped expert GEMM concatenated weight extent overflows");
  require(logical_weight_bytes ==
              (palette_layout
                   ? atlas.sources().front().logical_payload_bytes(0)
                   : checked_multiply(n, weight_row_bytes,
                                      "grouped expert GEMM weight extent overflows")),
          "grouped expert GEMM weight extent is inconsistent");
  if (palette_layout)
    require(atlas.column_parts() == 1 &&
                weight_row_bytes == palette_layout->index_row_stride_bytes,
            "common palette grouped expert layout is invalid");
  const auto scale_row_bytes = palette_layout
                                   ? palette_layout->group_width
                                   : geometry.has_scale_payload ? blocks_per_row : 0;
  const auto logical_scale_bytes =
      palette_layout ? palette_layout->metadata_offset_bytes
      : geometry.has_scale_payload
          ? checked_multiply(
                atlas.sources().front().logical_payload_bytes(1),
                atlas.column_parts(),
                "grouped expert GEMM concatenated scale extent overflows")
          : 0;
  require(
      !geometry.has_scale_payload ||
          logical_scale_bytes ==
              checked_multiply(n, scale_row_bytes,
                               "grouped expert GEMM scale extent overflows"),
      "grouped expert GEMM scale extent is inconsistent");

  const auto input_elements = checked_add(
      checked_multiply(spec.rows - 1, spec.input_row_stride_elements,
                       "grouped expert GEMM input extent overflows"),
      k, "grouped expert GEMM input extent overflows");
  const auto output_elements = checked_add(
      checked_multiply(choice_count - 1, spec.output_row_stride_elements,
                       "grouped expert GEMM output extent overflows"),
      output_columns, "grouped expert GEMM output extent overflows");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "grouped expert GEMM input bytes overflow");
  const auto output_bytes =
      checked_multiply(output_elements, spec.activation.output_element_bytes,
                       "grouped expert GEMM output bytes overflow");
  const auto route_bytes =
      checked_multiply(choice_count, sizeof(std::uint32_t),
                       "grouped expert GEMM route bytes overflow");
  require((int16 || spec.input.size_bytes >= input_bytes) &&
              spec.output.size_bytes >= output_bytes &&
              spec.selected_experts.size_bytes >= route_bytes,
          "grouped expert GEMM activation range is too small");

  // The grouped command reads all other descriptors while writing the exact
  // logical output. Rejecting overlap here keeps the retained dispatch valid
  // independently of caller-side scheduling and Vulkan aliasing behavior.
  const auto output_identity = spec.output.buffer.storage_identity();
  const auto output_overlaps = [&](const VulkanBufferSlice &read,
                                   std::size_t read_bytes) {
    return overlaps(output_identity, spec.output.offset_bytes, output_bytes,
                    read.buffer.storage_identity(), read.offset_bytes,
                    read_bytes);
  };
  require((int16 || !output_overlaps(spec.input, input_bytes)) &&
              !output_overlaps(spec.selected_experts, route_bytes) &&
              !output_overlaps(atlas.device_offset_table(),
                               atlas.device_offset_table().size_bytes),
          "grouped expert GEMM output overlaps an input range");
  for (std::size_t payload = 0; payload < atlas.payload_count(); ++payload)
    require(!output_overlaps(atlas.payload_range(payload),
                             atlas.payload_range(payload).size_bytes),
            "grouped expert GEMM output overlaps an input range");
  if (atlas.has_bias())
    require(!output_overlaps(atlas.bias_range(), atlas.bias_range().size_bytes),
            "grouped expert GEMM output overlaps an input range");

  require(!int16 ||
              (spec.activation.input ==
                   VulkanActivationStorageImplementation::Float32 &&
               supports_quantized_vulkan_grouped_int16(
                   *spec.runtime, atlas, spec.activation.computation_mode)),
          "grouped expert INT16 input is unsupported");
  const bool tiled = spec.expert_row_map.has_value();
  const bool shuffle =
      tiled && supports_quantized_vulkan_grouped_subgroup_reduction(
                   spec.runtime->capability_snapshot());
  if (tiled) {
    const auto &map = *spec.expert_row_map;
    const auto layout = quantized_vulkan_expert_row_map_layout(choice_count);
    require(int16 && map.buffer.is_valid() &&
                map.place == spec.runtime->place() &&
                map.buffer.runtime() == spec.runtime &&
                map.size_bytes >= layout.bytes &&
                !output_overlaps(map, layout.bytes),
            "grouped expert row map range is invalid");
  }
  const auto converted_layout =
      int16 ? quantized_vulkan_int16_input_scratch_layout(spec.rows, k)
            : QuantizedVulkanInputScratchLayout{};
  require(!int16 ||
              (gemm_input.buffer.is_valid() &&
               gemm_input.size_bytes >= converted_layout.bytes &&
               !output_overlaps(gemm_input, converted_layout.bytes)),
          "grouped expert converted input range is invalid");
  const auto input_stride = int16 ? converted_layout.row_stride_words
                                 : spec.input_row_stride_elements;
  const bool parallel_scalar =
      is_quantized_vulkan_scalar_format(format) &&
      spec.activation.computation_mode == ComputationMode::Performance;
  // Both Performance consumers partition K over lanes. Scalar tiles reuse one
  // input over eight columns; packed INT16 tiles retain two decoded columns.
  // Strict/floating packed modules keep their existing output-lane layout.
  const auto columns_per_group = parallel_scalar ? std::size_t{8}
                                 : int16         ? std::size_t{2}
                                                 : std::size_t{128};
  const auto groups_x =
      checked_add(n / columns_per_group, static_cast<std::size_t>(n % columns_per_group != 0),
                  "grouped expert GEMM group count overflows");
  return {geometry,
          format,
          converted_layout,
          expert_count,
          choice_count,
          k,
          n,
          weight_row_bytes,
          logical_weight_bytes,
          scale_row_bytes,
          logical_scale_bytes,
          input_bytes,
          output_bytes,
          route_bytes,
          input_stride,
          groups_x,
          int16,
          tiled,
          shuffle};
}

QuantizedVulkanGroupedExpertGemmSpec
freeze_grouped_expert_geometry(QuantizedVulkanGroupedExpertGemmSpec spec) {
  spec.atlas = nullptr;
  spec.input = {};
  spec.selected_experts = {};
  spec.output = {};
  spec.converted_input.reset();
  spec.expert_row_map.reset();
  spec.correlation = {};
  return spec;
}

std::vector<VulkanBufferSlice>
grouped_expert_static_reads(const QuantizedVulkanGroupedExpertAtlas &atlas) {
  std::vector<VulkanBufferSlice> result;
  result.reserve(atlas.payload_count() + 2);
  // Preserve the ordinary semantic input order used by layer root roles.
  // Native descriptor bindings have their own order and remain unchanged.
  result.push_back(atlas.payload_range(0));
  result.push_back(atlas.device_offset_table());
  if (atlas.payload_count() == 2)
    result.push_back(atlas.payload_range(1));
  if (atlas.has_bias())
    result.push_back(atlas.bias_range());
  return result;
}

class GroupedExpertInvocationOperation final
    : public VulkanInvocationOperation {
public:
  GroupedExpertInvocationOperation(
      const QuantizedVulkanGroupedExpertGemmSpec &spec,
      const GroupedExpertInvocationPlan &plan)
      : VulkanInvocationOperation(spec.runtime, operand_bytes(plan),
                                  operand_widths(spec, plan), {1},
                                  grouped_expert_static_reads(*spec.atlas)),
        atlas_(*spec.atlas), geometry_(freeze_grouped_expert_geometry(spec)),
        converted_(plan.int16), mapped_(plan.tiled) {}

  void publish_model_arguments(const VulkanBufferSlice &bank) const override {
    auto tail = bank;
    tail.offset_bytes += 4 * sizeof(vk::DeviceAddress);
    tail.size_bytes -= 4 * sizeof(vk::DeviceAddress);
    const auto payload = atlas_.payload_range(0);
    const auto offsets = atlas_.device_offset_table();
    const std::array model_operands{
        payload, atlas_.payload_count() == 2 ? atlas_.payload_range(1) : payload,
        atlas_.has_bias() ? atlas_.bias_range() : offsets, offsets};
    write_invocation_device_addresses(tail, model_operands);
  }

private:
  static std::vector<std::size_t>
  operand_bytes(const GroupedExpertInvocationPlan &plan) {
    std::vector<std::size_t> bytes{plan.int16 ? plan.converted_layout.bytes
                                              : plan.input_bytes,
                                   plan.output_bytes, plan.route_bytes};
    if (plan.tiled)
      bytes.push_back(
          quantized_vulkan_expert_row_map_layout(plan.choice_count).bytes);
    return bytes;
  }
  static std::vector<std::size_t>
  operand_widths(const QuantizedVulkanGroupedExpertGemmSpec &spec,
                 const GroupedExpertInvocationPlan &plan) {
    std::vector<std::size_t> widths{
        plan.int16 ? sizeof(std::uint32_t)
                   : spec.activation.input_element_bytes,
        spec.activation.output_element_bytes, sizeof(std::uint32_t)};
    if (plan.tiled)
      widths.push_back(sizeof(std::uint32_t));
    return widths;
  }
  void validate_operands(
      std::span<const VulkanBufferSlice> operands) const override {
    auto spec = geometry_;
    spec.atlas = &atlas_;
    if (converted_)
      spec.converted_input = operands[0];
    else
      spec.input = operands[0];
    spec.output = operands[1];
    spec.selected_experts = operands[2];
    if (mapped_)
      spec.expert_row_map = operands[3];
    (void)validate_grouped_expert_operands(spec);
  }
  // Only model-static authority and computation geometry persist between
  // invocations. Current source/output/route/map readers belong to the shared
  // retained physical owner's one-shot bindings.
  const QuantizedVulkanGroupedExpertAtlas atlas_;
  const QuantizedVulkanGroupedExpertGemmSpec geometry_;
  const bool converted_, mapped_;
};

} // namespace

PreparedSingleGpuFloat32Dispatch prepare_quantized_vulkan_grouped_expert_gemm(
    const QuantizedVulkanGroupedExpertGemmSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  if (!invocation_arguments)
    throw std::invalid_argument(
        "grouped expert GEMM requires its BDA argument frame");
  const auto plan = validate_grouped_expert_operands(spec);
  const auto &atlas = *spec.atlas;
  const auto palette_layout = atlas.sources().front().four_bit_palette_layout();
  const auto &geometry = plan.geometry;
  const auto &format = plan.format;
  const auto &converted_layout = plan.converted_layout;
  const auto &expert_count = plan.expert_count;
  const auto &choice_count = plan.choice_count;
  const auto &k = plan.k;
  const auto &n = plan.n;
  const auto &weight_row_bytes = plan.weight_row_bytes;
  const auto &logical_weight_bytes = plan.logical_weight_bytes;
  const auto &scale_row_bytes = plan.scale_row_bytes;
  const auto &logical_scale_bytes = plan.logical_scale_bytes;
  const auto &input_bytes = plan.input_bytes;
  const auto &output_bytes = plan.output_bytes;
  const auto &route_bytes = plan.route_bytes;
  const auto &input_stride = plan.input_stride;
  const auto &groups_x = plan.groups_x;
  const auto &int16 = plan.int16;
  const auto &tiled = plan.tiled;
  const auto &shuffle = plan.shuffle;
  const auto &gemm_input = int16 ? *spec.converted_input : spec.input;
  auto route_slice = spec.selected_experts;
  route_slice.size_bytes = route_bytes;
  GroupedExpertPushConstants push{
      {tiled ? 8U : 1U,
       checked_u32(k, "grouped expert GEMM K exceeds shader range"),
       checked_u32(n, "grouped expert GEMM N exceeds shader range"), 0,
       checked_u32(n, "grouped expert GEMM N exceeds shader range"),
       checked_u32(input_stride,
                   "grouped expert GEMM input stride exceeds shader range"),
       checked_u32(weight_row_bytes,
                   "grouped expert GEMM weight stride exceeds shader range"),
       checked_u32(spec.output_row_stride_elements,
                   "grouped expert GEMM output stride exceeds shader range"),
       atlas.has_bias() ? 1U : 0U,
       checked_u32(logical_weight_bytes,
                   "grouped expert GEMM weight extent exceeds shader range"),
       checked_u32(scale_row_bytes,
                   "grouped expert GEMM scale stride exceeds shader range"),
       checked_u32(logical_scale_bytes,
                   "grouped expert GEMM scale extent exceeds shader range")},
      0U,
      checked_u32(atlas.device_offset_index(0),
                  "grouped expert block index exceeds shader range"),
      checked_u32(geometry.has_scale_payload ? atlas.device_offset_index(1) : 0,
                  "grouped expert scale index exceeds shader range"),
      checked_u32(atlas.has_bias() ? atlas.device_bias_offset_index() : 0,
                  "grouped expert bias index exceeds shader range"),
      checked_u32(choice_count,
                  "grouped expert choice count exceeds shader range"),
      checked_u32(spec.active_expert_count,
                  "grouped expert active count exceeds shader range"),
      checked_u32(expert_count, "grouped expert count exceeds shader range"),
      checked_u32(atlas.column_parts(),
                  "grouped expert parts exceed shader range"),
      checked_u32(atlas.payload_range(0).size_bytes,
                  "grouped expert block range exceeds shader range"),
      checked_u32(palette_layout ? palette_layout->palette_offset_bytes
                  : geometry.has_scale_payload
                      ? atlas.payload_range(1).size_bytes
                      : 0,
                  "grouped expert scale range exceeds shader range"),
      checked_u32(spec.output_column_offset_elements,
                  "grouped expert output column exceeds shader range"),
      0,
      0,
      0};

  std::vector<VulkanBufferSlice> descriptors;
  descriptors.reserve(geometry.has_scale_payload ? 7 : 6);
  descriptors.push_back(atlas.payload_range(0));
  if (geometry.has_scale_payload)
    descriptors.push_back(atlas.payload_range(1));
  descriptors.push_back(gemm_input);
  descriptors.push_back(atlas.has_bias() ? atlas.bias_range()
                                         : atlas.device_offset_table());
  descriptors.push_back(spec.output);
  descriptors.push_back(route_slice);
  descriptors.push_back(atlas.device_offset_table());
  if (tiled)
    descriptors.push_back(*spec.expert_row_map);
  require(descriptors.size() ==
              QuantizedVulkanGroupedExpertGemmSpec::descriptor_count(
                  atlas.payload_count(), tiled),
          "grouped expert descriptor inventory differs from its ABI");

  std::vector<VulkanInvocationOperand> invocation_operands;
  {
    const auto input_element_bytes =
        int16 ? sizeof(std::uint32_t) : spec.activation.input_element_bytes;
    auto current_input = gemm_input;
    current_input.size_bytes = int16 ? converted_layout.bytes : input_bytes;
    auto current_output = spec.output;
    current_output.size_bytes = output_bytes;
    auto current_routes = spec.selected_experts;
    current_routes.size_bytes = route_bytes;
    invocation_operands.reserve(
        VulkanInvocationFrameLayout::grouped_projection_operands);
    invocation_operands.push_back({current_input, input_element_bytes, {}});
    invocation_operands.push_back(
        {current_output, spec.activation.output_element_bytes, {}});
    invocation_operands.push_back({current_routes, sizeof(std::uint32_t), {}});
    if (tiled) {
      auto current_map = *spec.expert_row_map;
      current_map.size_bytes =
          quantized_vulkan_expert_row_map_layout(choice_count).bytes;
      invocation_operands.push_back({current_map, sizeof(std::uint32_t), {}});
    }
    {
      if (!tiled)
        invocation_operands.push_back(
            {current_routes, sizeof(std::uint32_t), {}});
      const auto payload = atlas.payload_range(0);
      const auto scale =
          geometry.has_scale_payload ? atlas.payload_range(1) : payload;
      const auto offset_table = atlas.device_offset_table();
      const auto bias = atlas.has_bias() ? atlas.bias_range() : offset_table;
      invocation_operands.push_back({payload, sizeof(std::uint32_t), {}});
      invocation_operands.push_back({scale, sizeof(std::uint32_t), {}});
      invocation_operands.push_back(
          {bias, atlas.has_bias() ? sizeof(float) : sizeof(std::uint32_t), {}});
      invocation_operands.push_back({offset_table, sizeof(std::uint32_t), {}});
    }
  }

  const auto useful_arithmetic = checked_multiply(
      checked_multiply(
          checked_multiply(choice_count, k, "grouped expert work overflows"), n,
          "grouped expert work overflows"),
      std::size_t{2}, "grouped expert work overflows");
  const VulkanDeviceWorkload workload{
      choice_count,
      k,
      n,
      int16 ? converted_layout.bytes : input_bytes,
      checked_multiply(checked_add(logical_weight_bytes, logical_scale_bytes,
                                   "grouped expert weight work overflows"),
                       expert_count, "grouped expert weight work overflows"),
      output_bytes,
      useful_arithmetic};
  const FixedGroupedExpertPushConstants fixed_push{
      push, 0};
  const auto push_bytes = std::as_bytes(std::span(&fixed_push, 1));
  SingleGpuFloat32DispatchObservation observation;
  observation.kernel = grouped_expert_kernel_id(format, int16);
  observation.inputs = {gemm_input, spec.selected_experts};
  const auto static_reads = grouped_expert_static_reads(atlas);
  observation.inputs.insert(observation.inputs.end(), static_reads.begin(),
                            static_reads.end());
  if (tiled)
    observation.inputs.push_back(*spec.expert_row_map);
  observation.outputs = {spec.output};
  const auto native_variant =
      shuffle ? VulkanComputePipelineVariant::GroupedExpertInt16Row8Shuffle
      : tiled ? VulkanComputePipelineVariant::GroupedExpertInt16Row8
              : activation_pipeline_variant(spec.activation);
  const auto argument_variant =
      shuffle ? static_cast<VulkanComputePipelineVariant>(0x206)
      : tiled ? static_cast<VulkanComputePipelineVariant>(0x205)
              : static_cast<VulkanComputePipelineVariant>(
                    static_cast<std::uint32_t>(native_variant) + 0x100);
  const detail::SingleGpuFloat32InternalShaderInvocation invocation{
        *invocation_arguments, invocation_operands,
        argument_variant,
        grouped_expert_shader_words(
            format, spec.activation.computation_mode, int16, tiled,
            shuffle, spec.activation.input),
        offsetof(FixedGroupedExpertPushConstants, argument_address), spec.invocation_root};
  return detail::prepare_single_gpu_float32_internal_shader(
      {spec.runtime,
       invocation.shader_words,
       std::move(descriptors),
       push_bytes,
       grouped_expert_kernel_id(format, int16),
       {checked_u32(groups_x, "grouped expert X groups exceed Vulkan range"),
        checked_u32(choice_count,
                    "grouped expert Y groups exceed Vulkan range"),
        1},
       spec.correlation,
       workload,
       native_variant,
       std::move(observation)},
      &invocation);
}

RetainedSingleGpuFloat32Program
prepare_retained_quantized_vulkan_grouped_expert_gemm(
    const QuantizedVulkanGroupedExpertGemmSpec &spec,
    const VulkanBufferSlice &argument_bank) {
  const auto plan = validate_grouped_expert_operands(spec);
  auto operation =
      std::make_shared<const GroupedExpertInvocationOperation>(spec, plan);
  auto prepared =
      prepare_quantized_vulkan_grouped_expert_gemm(spec, &argument_bank);
  return RetainedSingleGpuFloat32Program::retain(
      std::move(prepared), argument_bank, std::move(operation));
}

QuantizedVulkanOperationSelection make_quantized_vulkan_operation_selection(
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident_weight,
    const TensorHandle &input, const std::optional<TensorHandle> &bias,
    const TensorHandle &output, std::size_t input_row_stride_elements,
    std::size_t output_row_stride_elements, std::size_t n_begin,
    std::size_t n_end,
    const QuantizedVulkanHostBridgeScratch *host_bridge_scratch) {
  require(source && resident_weight && input.is_valid() && output.is_valid() &&
              (!bias || bias->is_valid()) &&
              source.payload_count() == resident_weight.payload_count(),
          "quantized Vulkan operation binding is incomplete");
  require(!host_bridge_scratch ||
              (input.storage()->is_host_storage() &&
               output.storage()->is_host_storage() &&
               host_bridge_scratch->input.is_valid() &&
               host_bridge_scratch->output.is_valid() &&
               host_bridge_scratch->input.storage()->is_vulkan_storage() &&
               host_bridge_scratch->output.storage()->is_vulkan_storage()),
          "Q4.2 host bridge scratch binding is invalid");
  // Private host bridges start at zero; borrowed bridges and resident views
  // derive the strongest guarantee from the actual retained descriptor offset.
  const auto planned_alignment = [](const TensorHandle &tensor) {
    const auto &storage = tensor.storage();
    require(storage->is_host_storage() || storage->is_vulkan_storage(),
            "quantized Vulkan operation storage is unsupported");
    const auto offset =
        storage->is_host_storage() ? std::size_t{0}
                                   : storage->vulkan_descriptor_info(tensor.offset_bytes(), 1).offset;
    return quantized_vulkan_descriptor_offset_alignment(offset);
  };
  return {input_row_stride_elements,
          output_row_stride_elements,
          n_begin,
          n_end,
          quantized_vulkan_descriptor_offset_alignment(
              resident_weight.destination_offset(0)),
          quantized_vulkan_descriptor_offset_alignment(
              source.payload_count() > 1 ? resident_weight.destination_offset(1)
                                         : std::size_t{0}),
          planned_alignment(host_bridge_scratch ? host_bridge_scratch->input
                                                : input),
          bias ? planned_alignment(*bias) : std::size_t{1},
          planned_alignment(host_bridge_scratch ? host_bridge_scratch->output
                                                : output),
          static_cast<bool>(bias)};
}

struct QuantizedVulkanGemmCancellation::Control {
  enum class State { Active, CancellationRequested, Publishing, Settled };
  std::atomic<State> state{State::Active};

  bool cancelled() const noexcept {
    return state.load(std::memory_order_acquire) ==
           State::CancellationRequested;
  }

  bool claim_publication() noexcept {
    auto expected = State::Active;
    return state.compare_exchange_strong(expected, State::Publishing,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire);
  }

  void rollback_publication() noexcept {
    auto expected = State::Publishing;
    if (!state.compare_exchange_strong(expected, State::Active,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire))
      admitted_fault();
  }

  void settle(QuantizedVulkanGemmOutcome outcome) noexcept {
    const auto prior =
        state.exchange(State::Settled, std::memory_order_acq_rel);
    if ((outcome == QuantizedVulkanGemmOutcome::Published &&
         prior != State::Publishing) ||
        (outcome == QuantizedVulkanGemmOutcome::Cancelled &&
         prior != State::Active && prior != State::CancellationRequested))
      admitted_fault();
  }
};

namespace {

// Retains every authority and extent used to validate the deferred row table.
// Live tensor ranges and resident generations remain operation-local checks.
struct DeferredVariantKey {
  std::shared_ptr<VulkanRuntime> runtime;
  QuantizedVulkanSourceAuthority source;
  ComputationMode computation_mode;
  QuantizedVulkanOperationSelection operation;
  std::size_t n_begin;
  std::size_t n_end;
  std::size_t descriptor_count;
  std::size_t physical_weight_bytes;
  std::size_t physical_scale_bytes;
  std::size_t bias_bytes;
  std::size_t transient_device_bytes;
  VulkanActivationKernelBinding activation;
  QuantizedVulkanConvertedInputPolicy converted_input_policy;
  std::size_t maximum_rows;
  bool indirect_argument_bank = false;

  bool operator==(const DeferredVariantKey &other) const noexcept {
    return runtime == other.runtime && source.same_identity(other.source) &&
           computation_mode == other.computation_mode &&
           operation == other.operation && n_begin == other.n_begin &&
           n_end == other.n_end && descriptor_count == other.descriptor_count &&
           physical_weight_bytes == other.physical_weight_bytes &&
           physical_scale_bytes == other.physical_scale_bytes &&
           bias_bytes == other.bias_bytes &&
           transient_device_bytes == other.transient_device_bytes &&
           activation == other.activation &&
           converted_input_policy == other.converted_input_policy &&
           maximum_rows == other.maximum_rows &&
           indirect_argument_bank == other.indirect_argument_bank;
  }
};

// Prepared before submission and shared as const through exact settlement.
// Eviction only drops the cache's reference; live operations retain their
// table.
struct DeferredVariantTable {
  explicit DeferredVariantTable(
      DeferredVariantKey value,
      const std::function<QuantizedVulkanTunedVariant(std::size_t)> &select)
      : key(std::move(value)) {
    const auto k = key.source.logical_k();
    const auto n = key.source.logical_n();
    for (const auto rows : kPackedGemmTuningRowOrder) {
      if (rows > key.maximum_rows)
        continue;
      auto tuned = select(rows);
      auto candidate = std::move(tuned.variant);
      const bool converted = is_converted_input_accumulator(
          candidate.identity().accumulator_storage);
      const auto converted_bytes =
          converted ? converted_input_scratch_layout(
                          candidate.identity().accumulator_storage, rows, k)
                          .bytes
                    : std::size_t{0};
      has_converted_variant |= converted;
      maximum_converted_bytes =
          std::max(maximum_converted_bytes, converted_bytes);
      const auto requirements = make_quantized_vulkan_device_requirements(
          *key.runtime, candidate, key.n_begin, key.n_end, key.descriptor_count,
          std::max(
              {key.physical_weight_bytes, key.physical_scale_bytes,
               checked_multiply(
                   checked_multiply(rows, k, "Q4.2 deferred input overflows"),
                   tuned.activation.input_element_bytes,
                   "Q4.2 deferred input overflows"),
               converted_bytes, key.bias_bytes,
               checked_multiply(
                   checked_multiply(rows, n, "Q4.2 deferred output overflows"),
                   tuned.activation.output_element_bytes,
                   "Q4.2 deferred output overflows")}),
          checked_add(
              checked_add(key.physical_weight_bytes, key.physical_scale_bytes,
                          "Q4.2 deferred residency overflows"),
              checked_add(key.transient_device_bytes, converted_bytes,
                          "Q8ACT2 deferred conversion residency overflows"),
              "Q4.2 deferred residency overflows"),
          0);
      geometries[rows] =
          validate_quantized_vulkan_minimum_profile(*key.runtime, requirements);
      auto words = select_quantized_vulkan_shader_module(candidate.identity(),
                                                         tuned.activation);
      words = packed_projection_fixed_words(words, key.descriptor_count - 1);
      const std::array fixed_specialization{
          VulkanComputeSpecializationConstant(11, 1U),
          VulkanComputeSpecializationConstant(
              12, static_cast<std::uint32_t>(key.indirect_argument_bank))};
      pipelines[rows] = key.runtime->acquire_compute_pipeline(
                vulkan_kernel_identity(selected_kernel_id(candidate)),
                activation_pipeline_variant(tuned.activation), words, 0,
                sizeof(FixedProjectionPushConstants),
                candidate.identity().compiled_active_rows |
                    kProjectionFixedVariant,
                fixed_specialization);
      if (converted) {
        const auto storage_index =
            static_cast<std::size_t>(tuned.activation.input);
        const auto conversion_words = converted_input_shader_words(
            candidate.identity().accumulator_storage, storage_index);
        conversion_pipelines[rows] = key.runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(converted_input_kernel_id(
                candidate.identity().accumulator_storage)),
            activation_pipeline_variant(tuned.activation), conversion_words, 0,
            sizeof(FixedConversionPushConstants), kProjectionFixedVariant,
            fixed_specialization);
        if (!first_conversion_pipeline)
          first_conversion_pipeline = conversion_pipelines[rows];
        if (!first_conversion_kernel)
          first_conversion_kernel = converted_input_kernel_id(
              candidate.identity().accumulator_storage);
      }
      activations[rows] = tuned.activation;
      tuning_decisions[rows] = tuned.decision;
      tuning_candidate_counts[rows] = tuned.candidate_count;
      variants[rows] = std::move(candidate);
    }
  }

  DeferredVariantKey key;
  bool has_converted_variant = false;
  std::size_t maximum_converted_bytes = 0;
  std::array<QuantizedVulkanCompleteMVariantAuthority, 33> variants;
  std::array<VulkanActivationKernelBinding, 33> activations;
  std::array<QuantizedVulkanGemmTuningDecision, 33> tuning_decisions{};
  std::array<std::uint8_t, 33> tuning_candidate_counts{};
  std::array<QuantizedVulkanDispatchGeometry, 33> geometries;
  std::array<std::shared_ptr<const VulkanComputePipelineResources>, 33>
      pipelines;
  std::array<std::shared_ptr<const VulkanComputePipelineResources>, 33>
      conversion_pipelines;
  std::shared_ptr<const VulkanComputePipelineResources>
      first_conversion_pipeline;
  std::optional<VulkanKernelId> first_conversion_kernel;
};

// A runtime-local entry also retains the physical device and driver facts so
// that a result cannot be reused after a device or compiled candidate change.
struct GemmTuningKey {
  std::uint64_t runtime_identity = 0;
  std::array<std::uint8_t, VK_UUID_SIZE> device_uuid{};
  std::uint32_t driver_version = 0;
  std::uint32_t kernel_semantic_revision = 0;
  std::uint32_t candidate_set_revision = 0;
  QuantizedVulkanKernelPhysicalFormat physical_format =
      QuantizedVulkanKernelPhysicalFormat::GgufQ5_0;
  QuantizedVulkanConvertedInputPolicy converted_input_policy =
      QuantizedVulkanConvertedInputPolicy::FloatingOnly;
  VulkanKernelSelectionRequest request;
  VulkanActivationKernelBinding requested_activation;
  QuantizedVulkanArgumentAccess argument_access;

  bool operator==(const GemmTuningKey &) const = default;
};

struct GemmTuningEntry {
  GemmTuningKey key;
  QuantizedVulkanGemmTuningObservation observation;
};

// Eligibility inventory and strict replay preflight have different observable
// outcomes from ordinary tuning, although they share the serialized profile
// shape key. Only callers in the same mode join one first-use computation.
struct GemmTuningFirstUseKey {
  GemmTuningKey shape;
  bool preflight = false;
  bool eligibility_only = false;

  bool operator==(const GemmTuningFirstUseKey &) const = default;
};

// A candidate is a compiled module and shader-facing representation, not a
// model- or device-name rule. New kernel parameter forms enter through the
// canonical requirement registry and its stable compiled-module identity.
struct GemmTuningCandidate {
  VulkanKernelId kernel;
  VulkanActivationKernelBinding activation;
  std::optional<QuantizedVulkanProbeTail> tail = std::nullopt;
};

// Names every shader-facing activation field so an edited winner remains
// inspectable without relying on positional array conventions.
nlohmann::json tuning_binding_json(VulkanActivationKernelBinding binding) {
  return {{"input_implementation", static_cast<std::uint32_t>(binding.input)},
          {"output_implementation", static_cast<std::uint32_t>(binding.output)},
          {"computation_mode",
           static_cast<std::uint32_t>(binding.computation_mode)},
          {"input_element_bytes", binding.input_element_bytes},
          {"output_element_bytes", binding.output_element_bytes}};
}

// Encodes the complete reusable shape/device authority without runtime-local
// pointer or allocation identities; omitted source identity is not a selector.
nlohmann::json tuning_key_json(const GemmTuningKey &key) {
  const auto &r = key.request;
  return {
      {"device_uuid", key.device_uuid},
      {"driver_version", key.driver_version},
      {"kernel_semantic_revision", key.kernel_semantic_revision},
      {"candidate_set_revision", key.candidate_set_revision},
      {"physical_format", static_cast<std::uint32_t>(key.physical_format)},
      {"converted_input_policy",
       static_cast<std::uint32_t>(key.converted_input_policy)},
      {"request",
       {{"operation", static_cast<std::uint32_t>(r.operation)},
        {"argument_access", key.argument_access == QuantizedVulkanArgumentAccess::Indirect
                                ? "indirect" : "direct"},
        {"input_storage", static_cast<std::uint32_t>(r.input_storage)},
        {"output_storage", static_cast<std::uint32_t>(r.output_storage)},
        {"computation_mode", static_cast<std::uint32_t>(r.computation_mode)},
        {"rows", r.rows},
        {"k", r.k},
        {"n", r.n},
        {"blocks_per_row", r.blocks_per_row},
        {"weight_descriptor_alignment_bytes",
         r.weight_descriptor_alignment_bytes},
        {"scale_descriptor_alignment_bytes",
         r.scale_descriptor_alignment_bytes},
        {"input_descriptor_alignment_bytes",
         r.input_descriptor_alignment_bytes},
        {"bias_descriptor_alignment_bytes", r.bias_descriptor_alignment_bytes},
        {"output_descriptor_alignment_bytes",
         r.output_descriptor_alignment_bytes},
        {"integral_packed_k", r.integral_packed_k},
        {"padded_input_stride", r.padded_input_stride},
        {"padded_output_stride", r.padded_output_stride},
        {"has_bias", r.has_bias},
        {"partial_n", r.partial_n},
        {"partial_k", r.partial_k}}},
      {"requested_activation", tuning_binding_json(key.requested_activation)}};
}

// Retains the compiled kernel and its numeric representation as one candidate.
nlohmann::json tuning_candidate_json(const GemmTuningCandidate &candidate) {
  nlohmann::json identity{
      {"kernel", static_cast<std::uint32_t>(candidate.kernel)},
      {"activation", tuning_binding_json(candidate.activation)}};
  if (candidate.tail)
    identity["tail"] = {
        {"kernel", static_cast<std::uint32_t>(candidate.tail->kernel)},
        {"activation", tuning_binding_json(candidate.tail->activation)}};
  return identity;
}

// Names the source measurement outcome independently of later table replay.
const char *
tuning_measurement_status(QuantizedVulkanGemmTuningDecision decision) noexcept {
  switch (decision) {
  case QuantizedVulkanGemmTuningDecision::Measured:
    return "complete";
  case QuantizedVulkanGemmTuningDecision::MeasuredPrefix:
    return "measured_prefix";
  case QuantizedVulkanGemmTuningDecision::DeterministicCandidate:
    return "deterministic_singleton";
  case QuantizedVulkanGemmTuningDecision::TimingUnavailable:
    return "timing_unavailable";
  case QuantizedVulkanGemmTuningDecision::BudgetExhausted:
    return "budget_exhausted";
  case QuantizedVulkanGemmTuningDecision::MeasurementFailed:
    return "measurement_failed";
  case QuantizedVulkanGemmTuningDecision::EligibleOnly:
    return "eligible_not_benchmarked";
  case QuantizedVulkanGemmTuningDecision::ReplayRejected:
    return "replay_rejected";
  default:
    return "invalid";
  }
}

// Accepts only source outcomes that can be saved as measurement provenance.
std::optional<QuantizedVulkanGemmTuningDecision>
parse_tuning_measurement_status(std::string_view status) noexcept {
  for (const auto decision :
       {QuantizedVulkanGemmTuningDecision::Measured,
        QuantizedVulkanGemmTuningDecision::MeasuredPrefix,
        QuantizedVulkanGemmTuningDecision::DeterministicCandidate,
        QuantizedVulkanGemmTuningDecision::TimingUnavailable,
        QuantizedVulkanGemmTuningDecision::BudgetExhausted,
        QuantizedVulkanGemmTuningDecision::MeasurementFailed,
        QuantizedVulkanGemmTuningDecision::EligibleOnly})
    if (status == tuning_measurement_status(decision))
      return decision;
  return std::nullopt;
}

class ScratchGemmCompletion final : public QuantizedVulkanGemmCompletionRoute {
public:
  void complete(std::uint64_t, QuantizedVulkanGemmOutcome) noexcept override {}
};

// Floating kernels other than Q5_0 use the implicit shape-based resolver.
// Use the same candidate identity for scratch timing and ordinary execution.
std::optional<VulkanKernelId> preferred_tuning_kernel(
    const QuantizedVulkanSourceAuthority &source,
    std::optional<VulkanKernelId> kernel) {
  if (kernel && (source.format(0) == QuantizedVulkanPhysicalFormat::GgufQ5_0 ||
                 is_int8_input_kernel(*kernel) || is_int16_input_kernel(*kernel) ||
                 is_packed_prefill_matrix_kernel(*kernel)))
    return kernel;
  return std::nullopt;
}

using ProbeRole = QuantizedVulkanTransientDevicePlan::Role;
constexpr auto kProbeArguments = static_cast<std::size_t>(ProbeRole::Count);

struct ProbeLayout {
  QuantizedVulkanTransientDevicePlan device;
  std::size_t input_bytes;
  QuantizedVulkanProbeRequirements round;

  bool fits(const VulkanInitializedBufferPool &pool) const {
    // A role can be a small sublease of a much larger serving allocation.
    // Its grant is stable even while another round is using it. Occupancy
    // is serialized separately by the tuning scratch owner.
    const auto capacity = [&](std::size_t role) {
      const auto granted = pool.snapshot(role);
      return granted.free_bytes + granted.reserved_bytes + granted.used_bytes;
    };
    if (pool.backing_count() <= kProbeArguments ||
        round.argument_bytes > capacity(kProbeArguments))
      return false;
    for (std::size_t i = 0; i < kProbeArguments; ++i)
      if (device.bytes(static_cast<ProbeRole>(i)) > capacity(i))
        return false;
    return true;
  }
};

// Every wide candidate consumes one frame. Only the bounded schedule
// consumes additional frames. Children use the same alignment as execution.
std::size_t probe_frames(std::size_t rows, std::size_t candidates) {
  require(rows && candidates && candidates <= kMaximumQuantizedVulkanTuningCandidates,
          "invalid packed GEMM timing geometry");
  return checked_add(candidates, (rows - 1) / kQuantizedVulkanMaximumPhysicalRows,
                     "packed probe count overflows");
}

std::size_t probe_stride(std::size_t alignment) {
  const auto stride = checked::try_align_up(
      kQuantizedVulkanGemmMaximumArgumentFrameBytes,
      std::max<std::size_t>(1, alignment));
  if (!stride)
    throw std::overflow_error("packed probe argument stride overflows");
  return stride.value();
}

ProbeLayout probe_layout(
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanOperationSelection &operation, std::size_t rows,
    VulkanActivationKernelBinding activation,
    std::span<const GemmTuningCandidate> candidates, std::size_t alignment,
    QuantizedVulkanArgumentAccess access) {
  const auto input = checked_multiply(
      checked_row_extent(rows, operation.input_row_stride_elements,
                         source.logical_k(), "packed tuning input extent"),
      activation.input_element_bytes, "packed tuning input bytes");
  // Device fills are word-sized even for a final odd half element. The
  // logical handle remains exact. Padding belongs to this private lease.
  const auto padded = checked::try_align_up(input, sizeof(std::uint32_t));
  if (!padded)
    throw std::overflow_error("packed tuning input padding overflows");
  const auto output = checked_multiply(
      checked_row_extent(rows, operation.output_row_stride_elements,
                         source.logical_n(), "packed tuning output extent"),
      activation.output_element_bytes, "packed tuning output bytes");
  const auto bias = operation.has_bias
      ? checked_multiply(source.logical_n(), sizeof(float), "packed tuning bias bytes")
      : 0;
  // An INT16 row covers either converted format, including a different
  // converter chosen for a short final tile.
  const auto converts = [](VulkanKernelId kernel) {
    return is_int16_input_kernel(kernel) || is_int8_input_kernel(kernel);
  };
  const bool converted = std::ranges::any_of(candidates, [&](const auto &candidate) {
    return converts(candidate.kernel) ||
           (candidate.tail && converts(candidate.tail->kernel));
  });
  const auto conversion = converted
      ? quantized_vulkan_int16_input_scratch_layout(rows, source.logical_k()).bytes
      : 0;
  return {{padded.value(), conversion, bias, output}, input,
          quantized_vulkan_probe_requirements(rows, candidates.size(), alignment, access)};
}

// The prepared copy retains this staging lease until its own fence or
// the covering GEMM command settles.
std::optional<TensorHandle> packed_transfer_staging(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::shared_ptr<VulkanInitializedBufferPool> &pool,
    std::size_t role, std::size_t bytes) {
  constexpr auto device_roles = static_cast<std::size_t>(
      QuantizedVulkanTransientDevicePlan::Role::Count);
  if (!pool || pool->backing_count() < device_roles + 3)
    return std::nullopt;
  if (bytes % sizeof(std::uint32_t))
    throw std::invalid_argument(
        "packed transfer staging is not word aligned");
  auto lease = pool->try_acquire(device_roles + role, bytes, 256);
  if (!lease)
    throw std::length_error(
        "initialized packed transfer staging is exhausted");
  const auto words =
      checked::try_narrow<std::int64_t>(bytes / sizeof(std::uint32_t));
  if (!words)
    throw std::overflow_error("packed transfer staging shape overflows");
  return TensorHandle(TensorDesc::u32({words.value()}),
                      TensorStorage::make_vulkan(runtime->place(),
                                                 TensorMemoryKind::GpuStaging,
                                                 std::move(*lease)));
}

// One owner per comparison. A round borrows its single input, bias,
// conversion window and write-only result. Distinct CPU argument frames
// stay immutable until every command in that round has settled.
struct ProbeWorkspace {
  TensorHandle input;
  std::optional<TensorHandle> bias;
  TensorHandle output;
  TensorHandle conversion;
  std::optional<VulkanInitializedBufferPool::Lease> argument_lease;
  VulkanBufferSlice arguments;
  std::shared_ptr<vk::UniqueQueryPool> queries;
  std::shared_ptr<ScratchGemmCompletion> completion =
      std::make_shared<ScratchGemmCompletion>();
  std::vector<VulkanBufferSlice> initialize;
  QuantizedVulkanGemmAuthority owner;

  ProbeWorkspace(const std::shared_ptr<VulkanRuntime> &runtime, const ProbeLayout &layout,
                 VulkanActivationKernelBinding activation, std::size_t count,
                 VulkanInitializedBufferPool *pool)
      : owner({layout.round.frames, checked_multiply(8, layout.round.frames,
                                                "probe descriptor count overflows"),
               0, 0}) {
    const auto &plan = layout.device;
    const auto tensor = [&](ProbeRole role, TensorDType dtype, std::size_t width) {
      const auto storage = plan.allocate(runtime, role, pool);
      const auto bytes = plan.bytes(role);
      if (role == ProbeRole::Input || role == ProbeRole::Bias)
        initialize.push_back({runtime->place(), storage->vulkan_buffer(),
                              storage->vulkan_base_offset_bytes(), bytes, storage});
      return full_activation_handle(storage,
          role == ProbeRole::Input ? layout.input_bytes : bytes, dtype, width);
    };
    input = tensor(ProbeRole::Input, activation_dtype(activation.input),
                   activation.input_element_bytes);
    output = tensor(ProbeRole::Output, activation_dtype(activation.output),
                    activation.output_element_bytes);
    if (plan.bytes(ProbeRole::Bias))
      bias.emplace(tensor(ProbeRole::Bias, TensorDType::Float32, sizeof(float)));
    if (plan.bytes(ProbeRole::ConvertedInput))
      conversion = tensor(ProbeRole::ConvertedInput, TensorDType::UInt32,
                          sizeof(std::uint32_t));
    const auto bytes = layout.round.argument_bytes;
    if (pool) {
      argument_lease = pool->try_acquire(
          kProbeArguments, bytes,
          runtime->capability_snapshot().min_storage_buffer_offset_alignment);
      require(argument_lease.has_value(),
              "packed tuning argument backing is occupied");
      arguments = {runtime->place(), argument_lease->buffer(),
                   static_cast<std::size_t>(argument_lease->offset()), bytes};
    } else {
      arguments = {runtime->place(),
                   runtime->create_buffer(bytes, vk::BufferUsageFlagBits::eStorageBuffer,
                       vk::MemoryPropertyFlagBits::eHostVisible |
                           vk::MemoryPropertyFlagBits::eHostCoherent,
                       false, VulkanBufferMappingMode::Persistent),
                   0, bytes};
    }
    queries = std::make_shared<vk::UniqueQueryPool>(
        runtime->device().createQueryPoolUnique(vk::QueryPoolCreateInfo(
            {}, vk::QueryType::eTimestamp, checked_u32(2 * count, "probe query count"))));
  }
};

PreparedQuantizedVulkanGemm prepare_probe(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident,
    const QuantizedVulkanOperationSelection &operation, std::size_t rows,
    const GemmTuningCandidate &candidate, ProbeWorkspace &work,
    std::size_t offset, const VulkanBufferSlice &arguments,
    std::optional<VulkanBufferSlice> roots) {
  const auto physical_rows = packed_prefill_kernel(candidate.kernel)
      ? rows : std::min(rows, kQuantizedVulkanMaximumPhysicalRows);
  auto scratch_variant = select_quantized_vulkan_complete_m_variant(
      source, candidate.activation.computation_mode,
      vulkan_activation_storage_mode(candidate.activation.input),
      vulkan_activation_storage_mode(candidate.activation.output), physical_rows,
      operation, *runtime, preferred_tuning_kernel(source, candidate.kernel));
  require(selected_kernel_id(scratch_variant) == candidate.kernel,
          "tuning scratch selected a different packed candidate");
  auto interval = std::make_shared<QuantizedVulkanProbeInterval>();
  interval->queries = work.queries;
  interval->first = checked_u32(2 * offset, "probe query offset");
  if (!offset)
    interval->initialize.swap(work.initialize);
  QuantizedVulkanGemmSpec spec{
      runtime,
      source,
      resident,
      std::move(scratch_variant),
      work.input,
      work.bias,
      work.output,
      operation.input_row_stride_elements,
      operation.output_row_stride_elements,
      operation.n_begin,
      operation.n_end,
      offset + 1,
      {},
      work.completion,
      nullptr,
      {},
      QuantizedVulkanDeferredBatchRole::None,
      {},
      0,
      0,
      {},
      false,
      std::nullopt,
      candidate.activation,
      std::move(interval),
      true};
  spec.logical_rows = rows;
  spec.probe_tail = candidate.tail;
  // Use the same indirect load as the retained service command. Each
  // physical probe publishes to its own cell on the host before submission.
  spec.invocation_argument_root = std::move(roots);
  // This authority only admits this ordered comparison. The probe
  // recording serializes the shared physical ranges between candidates.
  spec.ordered_composition_identity = 1;
  spec.ordered_composition_scratch = work.conversion;
  return work.owner.prepare(std::move(spec), &arguments);
}

bool measure_probe_round(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident,
    const QuantizedVulkanOperationSelection &operation, std::size_t rows,
    const ProbeLayout &layout, ProbeWorkspace &work,
    std::span<const GemmTuningCandidate> candidates,
    std::span<const std::size_t> order, std::span<std::uint64_t> ticks) {
  const auto scratch_operation = make_quantized_vulkan_operation_selection(
      source, resident, work.input, work.bias, work.output,
      operation.input_row_stride_elements, operation.output_row_stride_elements,
      operation.n_begin, operation.n_end);
  std::vector<PreparedQuantizedVulkanGemm> ready;
  std::vector<PreparedQuantizedVulkanGemm *> batch;
  std::vector<vk::CommandBuffer> commands;
  ready.reserve(order.size());
  batch.reserve(order.size());
  commands.reserve(order.size());
  std::vector<std::uint64_t> timestamps(4 * order.size());
  // All host writes precede a single submit. Lay out aligned argument
  // frames followed by tightly packed pointers, even for a sliced candidate.
  // Neither range can be reused until complete_batch returns.
  auto banks = work.arguments;
  banks.size_bytes -= layout.round.root_bytes;
  auto roots = work.arguments;
  roots.offset_bytes += banks.size_bytes;
  roots.size_bytes = layout.round.root_bytes;
  const auto take = [](VulkanBufferSlice &remaining, std::size_t count,
                       std::size_t stride) {
    const auto bytes = checked_multiply(count, stride, "tuning argument range overflows");
    require(remaining.size_bytes >= bytes, "packed tuning argument bank exhausted");
    auto slice = remaining;
    slice.size_bytes = bytes;
    remaining.offset_bytes += bytes;
    remaining.size_bytes -= bytes;
    return slice;
  };
  for (const auto index : order) {
    const auto &candidate = candidates[index];
    const auto frames = packed_prefill_kernel(candidate.kernel) ? 1 : probe_frames(rows, 1);
    const auto arguments = take(banks, frames, layout.round.frame_stride);
    std::optional<VulkanBufferSlice> cells;
    if (layout.round.root_bytes)
      cells = take(roots, frames, sizeof(VulkanBufferInvocationAddress));
    ready.push_back(prepare_probe(runtime, source, resident, scratch_operation, rows,
                                  candidate, work, batch.size(), arguments, std::move(cells)));
    batch.push_back(&ready.back());
  }
  require(PreparedQuantizedVulkanGemm::try_submit_batch(batch, commands),
          "packed tuning round rejected its private commands");
  runtime->instrumentation().gemm_tuning_probe_count.fetch_add(
      order.size(), std::memory_order_relaxed);
  if (!PreparedQuantizedVulkanGemm::complete_batch(batch))
    return false;

  // One read of only the pairs used this round. Never reuse an old value
  // from a position dropped by elimination.
  const auto result = vkGetQueryPoolResults(
      static_cast<VkDevice>(runtime->device()),
      static_cast<VkQueryPool>(**work.queries), 0,
      checked_u32(2 * order.size(), "probe readback count"),
      timestamps.size() * sizeof(std::uint64_t), timestamps.data(),
      2 * sizeof(std::uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
  if (result != VK_SUCCESS)
    return false;
  for (std::size_t i = 0; i < order.size(); ++i) {
    const auto *pair = timestamps.data() + 4 * i;
    if (!pair[1] || !pair[3])
      return false;
    const auto elapsed = vulkan_elapsed_timestamp_ticks(
        pair[0], pair[2], runtime->capability_snapshot().timestamp_valid_bits);
    if (!elapsed)
      return false;
    ticks[i] = elapsed;
  }
  return true;
}

} // namespace

QuantizedVulkanProbeRequirements quantized_vulkan_probe_requirements(
    std::size_t rows, std::size_t candidates, std::size_t alignment,
    QuantizedVulkanArgumentAccess access) {
  const auto frames = probe_frames(rows, candidates);
  const auto stride = probe_stride(alignment);
  const auto banks = checked_multiply(frames, stride, "packed probe banks overflow");
  const auto roots = access == QuantizedVulkanArgumentAccess::Indirect
      ? checked_multiply(frames, sizeof(VulkanBufferInvocationAddress),
                         "packed probe roots overflow")
      : 0;
  // A frame retains a product and possibly an input conversion until
  // the covering fence. Both read the same arguments.
  return {frames, stride,
          checked_add(banks, roots, "packed probe argument storage overflows"), roots,
          checked_multiply(frames, 2, "packed probe timing capacity overflows")};
}

// This object is shared only for an explicitly selected profile. Construction
// validates a replay once, or replaces the named destination before the first
// owner starts calibration. Normal serving and startup caches need no table.
struct QuantizedVulkanTuningTable {
  const std::string save_path, load_path;
  // Serializes the explicit index and file transaction across device owners.
  // For S rows, K key bytes and B record bytes, lookup with a copy or append
  // costs O(K log(S+1) + B). Replacing an eligibility placeholder also
  // copies and serializes the whole profile, linear in total profile bytes.
  // Append, flush or rename can block. No other tuning lock nests here.
  std::mutex mutex;
  std::map<std::string, nlohmann::json> entries;

  QuantizedVulkanTuningTable(const std::string &save, const std::string &load)
      : save_path(save), load_path(load) {
    if (!load_path.empty() && !save_path.empty())
      throw QuantizedVulkanTuningProfileError(
          "packed GEMM tuning save and load are mutually exclusive");
    if (!load_path.empty()) {
      std::ifstream input(load_path);
      if (!input)
        throw QuantizedVulkanTuningProfileError(
            "packed GEMM tuning table cannot be opened");
      std::string line;
      while (std::getline(input, line)) {
        try {
          const auto record = nlohmann::json::parse(line);
          if (!record.is_object() ||
              record.at("schema") != 4 || !record.at("key").is_object() ||
              !record.at("selected").is_object() ||
              !record.at("recommended").is_object() ||
              !record.at("measurement_status").is_string() ||
              !record.at("candidates").is_array() ||
              !record.at("samples").is_array())
            throw std::invalid_argument("invalid record");
          const auto &key = record.at("key");
          const auto &selected = record.at("selected");
          const auto &recommended = record.at("recommended");
          const auto source_decision = parse_tuning_measurement_status(
              record.at("measurement_status").get<std::string>());
          const auto valid_candidate = [](const nlohmann::json &value) {
            const auto pair = [](const nlohmann::json &item) {
              return item.is_object() && item.at("kernel").is_number_unsigned() &&
                     item.at("activation").is_object();
            };
            return pair(value) &&
                (value.size() == 2 ||
                 (value.size() == 3 && value.at("tail").size() == 2 &&
                  pair(value.at("tail"))));
          };
          const bool prefix =
              source_decision == QuantizedVulkanGemmTuningDecision::MeasuredPrefix;
          if (record.size() != (prefix ? 8 : 7) ||
              (prefix && (!record.at("completed_rounds").is_number_unsigned() ||
                          record.at("completed_rounds").get<std::uint64_t>() == 0)))
            throw std::invalid_argument("invalid completed tuning rounds");
          if (key.size() != 8 || !valid_candidate(selected) ||
              !valid_candidate(recommended) || !source_decision)
            throw std::invalid_argument("invalid record shape");
          for (const auto &sample : record.at("samples"))
            if (!sample.is_object() || sample.size() != 2 ||
                !sample.at("candidate").is_object() ||
                !sample.at("median_device_ticks").is_number_unsigned() ||
                sample.at("median_device_ticks").get<std::uint64_t>() == 0)
              throw std::invalid_argument("invalid sample");
          if (!entries.emplace(key.dump(), record).second)
            throw std::invalid_argument("duplicate shape");
        } catch (const std::exception &) {
          throw QuantizedVulkanTuningProfileError(
              "packed GEMM tuning table has an invalid record");
        }
      }
      if (!input.eof())
        throw QuantizedVulkanTuningProfileError(
            "packed GEMM tuning table read failed");
    } else if (!save_path.empty()) {
      std::ofstream output(save_path, std::ios::trunc);
      if (!output)
        throw QuantizedVulkanTuningProfileError(
            "packed GEMM tuning table cannot be written");
    }
  }
};

std::shared_ptr<QuantizedVulkanTuningTable>
open_quantized_vulkan_tuning_table(const std::string &save_path,
                                   const std::string &load_path) {
  if (save_path.empty() && load_path.empty())
    return {};
  return std::make_shared<QuantizedVulkanTuningTable>(save_path, load_path);
}

struct QuantizedVulkanGemmAuthority::State {
  struct ActiveOperation {
    std::vector<PhysicalAccessRange> ranges;
    std::uint64_t ordered_composition_identity = 0;
    std::uint64_t diagnostic_weight_identity = 0;
    std::uint32_t diagnostic_semantic = 0;
    std::uint32_t diagnostic_core_bank = 0;
    VulkanDispatchCorrelation correlation;
    bool active = false;
    std::size_t live_index = 0;
  };

  explicit State(QuantizedVulkanGemmLimits value,
                 QuantizedVulkanGemmTuningParameters tuning_value,
                 TensorHandle scratch, std::size_t scratch_slot_bytes,
                 std::shared_ptr<VulkanInitializedBufferPool> transient,
                 std::shared_ptr<VulkanInitializedBufferPool> tuning_pool,
                 bool serial_shared_conversion_value)
      : limits(value),
        initialized_transient(std::move(transient)),
        initialized_tuning(std::move(tuning_pool)),
        shared_converted_input_scratch(std::move(scratch)),
        shared_converted_input_scratch_slot_bytes(scratch_slot_bytes),
        shared_converted_input_scratch_slots(
            scratch_slot_bytes
                ? shared_converted_input_scratch.accessible_size_bytes() /
                      scratch_slot_bytes
                : 0),
        serial_shared_conversion(serial_shared_conversion_value),
        tuning(std::move(tuning_value)) {
    prepare_operation_slots(value.operations);
    if (!tuning.shared_table)
      tuning.shared_table = open_quantized_vulkan_tuning_table(
          tuning.save_path, tuning.load_path);
    else if (tuning.shared_table->save_path != tuning.save_path ||
             tuning.shared_table->load_path != tuning.load_path)
      throw QuantizedVulkanTuningProfileError(
          "packed GEMM tuning owner differs from the requested paths");
  }
  // Prepare the new indexing inventory before changing the admitted limits.
  // There are no live operations while the arrays grow or shrink.
  void prepare_operation_slots(std::size_t count) {
    std::vector<ActiveOperation> active(count);
    std::vector<std::size_t> live, free;
    live.reserve(count);
    free.reserve(count);
    for (std::size_t slot = 0; slot < count; ++slot)
      free.push_back(slot);
    // Keep the lowest-free-slot policy for deterministic scratch placement.
    // Pointer iterators avoid the Debug checked-iterator bookkeeping locks.
    if (!free.empty())
      std::make_heap(free.data(), free.data() + free.size(),
                     std::greater<std::size_t>{});
    deferred_tables.reserve(count);
    active_operations.swap(active);
    live_operations.swap(live);
    free_operations.swap(free);
  }

  mutable std::mutex mutex;
  QuantizedVulkanGemmLimits limits;
  QuantizedVulkanGemmSnapshot snapshot{true};
  std::vector<ActiveOperation> active_operations;
  // Stable slots own ranges; these preallocated indices track only occupancy.
  // All three containers are governed by mutex and changed at admission/retirement.
  std::vector<std::size_t> live_operations, free_operations;
  std::shared_ptr<VulkanInitializedBufferPool> initialized_transient;
  std::shared_ptr<VulkanInitializedBufferPool> initialized_tuning;
  // Independent preallocated slices normally belong to admitted operations.
  // A wide-serving backend can use one slice for tiled conversions. Every
  // such invocable records a dependency before overwriting the prior input.
  TensorHandle shared_converted_input_scratch;
  std::size_t shared_converted_input_scratch_slot_bytes = 0;
  std::size_t shared_converted_input_scratch_slots = 0;
  bool serial_shared_conversion = false;
  // This preparation-only lock never covers admission, device work or
  // settlement. The cache cannot grow with request count and has no
  // back-reference from a table.
  std::mutex deferred_tables_mutex;
  std::vector<std::shared_ptr<const DeferredVariantTable>> deferred_tables;
  KeyedFirstUse<DeferredVariantKey, std::shared_ptr<const DeferredVariantTable>>
      deferred_first_use;
  std::size_t next_deferred_table = 0;
  // The arena is sized for a single shape. Hold it across R rounds of C
  // candidates and F total frames per round. Local bookkeeping costs
  // O(C*R^2) for sorted samples plus O(R*F^2) for command preparation
  // and live range checks with fixed descriptor counts. The private owner
  // and the runtime take their own pool, pipeline and submission locks.
  // Allocation, pipeline creation, a fence per round and error output can
  // block. Resolve children first. Neither tuning cache nests here.
  std::mutex tuning_scratch_mutex;
  // S shapes, up to C samples each. Lookup or a reallocating append takes
  // O(S), replacement O(1+C) with final release, readback O(S*(1+C)) with
  // allocation. No file I/O, GPU wait or nested pool lock.
  std::mutex tuning_cache_mutex;
  QuantizedVulkanGemmTuningParameters tuning;
  KeyedFirstUse<GemmTuningFirstUseKey, std::shared_ptr<const GemmTuningEntry>>
      tuning_first_use;
  std::vector<std::shared_ptr<const GemmTuningEntry>> tuning_entries;
  std::size_t next_tuning_entry = 0;

  // Completes all fallible row preparation before publishing a reusable table.
  std::shared_ptr<const DeferredVariantTable> prepare_deferred_variants(
      DeferredVariantKey key,
      const std::function<QuantizedVulkanTunedVariant(std::size_t)> &select) {
    {
      std::lock_guard lock(deferred_tables_mutex);
      for (const auto &table : deferred_tables)
        if (table->key == key &&
            table->variants[2].authenticates_source(key.source))
          return table;
    }
    return deferred_first_use.run(key, [&] {
      {
        std::lock_guard lock(deferred_tables_mutex);
        for (const auto &table : deferred_tables)
          if (table->key == key &&
              table->variants[2].authenticates_source(key.source))
            return table;
      }
      // All tuning, row geometry, and driver pipeline work is outside the
      // table-cache mutex. A same-key waiter owns the pending first-use result.
      auto table = std::make_shared<const DeferredVariantTable>(key, select);
      {
        std::lock_guard lock(deferred_tables_mutex);
        if (deferred_tables.size() < limits.operations) {
          deferred_tables.push_back(table);
        } else {
          deferred_tables[next_deferred_table] = table;
          next_deferred_table =
              (next_deferred_table + 1) % deferred_tables.size();
        }
      }
      return std::shared_ptr<const DeferredVariantTable>{table};
    });
  }

  // Takes the complete prepared access set before locking; the live slot owns
  // this same allocation only after every alias and capacity check succeeds.
  std::size_t reserve(const QuantizedVulkanGemmLimits &demand,
                      std::vector<PhysicalAccessRange> ranges,
                      std::uint64_t ordered_composition_identity,
                      std::uint64_t diagnostic_weight_identity,
                      std::uint32_t diagnostic_semantic,
                      std::uint32_t diagnostic_core_bank,
                      VulkanDispatchCorrelation correlation) {
    if (ranges.empty())
      admitted_fault();
    // O(R^2 + L*R*live_ranges + log C), where L is live operations and C
    // configured slots. No scan of inactive capacity and no index allocation.
    std::lock_guard lock(mutex);
    if (!snapshot.accepting)
      throw std::invalid_argument("Q4.2 execution authority is stopped");
    const auto fits = [](std::size_t used, std::size_t requested,
                         std::size_t limit) {
      return requested <= limit && used <= limit - requested;
    };
    if (!fits(snapshot.operations, demand.operations, limits.operations) ||
        !fits(snapshot.descriptors, demand.descriptors, limits.descriptors) ||
        !fits(snapshot.transfers, demand.transfers, limits.transfers) ||
        !fits(snapshot.transient_device_bytes, demand.transient_device_bytes,
              limits.transient_device_bytes)) {
      std::fprintf(
          stderr,
          "Q4.2 capacity used/requested/limit: operations=%zu/%zu/%zu "
          "descriptors=%zu/%zu/%zu transfers=%zu/%zu/%zu bytes=%zu/%zu/%zu\n",
          snapshot.operations, demand.operations, limits.operations,
          snapshot.descriptors, demand.descriptors, limits.descriptors,
          snapshot.transfers, demand.transfers, limits.transfers,
          snapshot.transient_device_bytes, demand.transient_device_bytes,
          limits.transient_device_bytes);
      throw std::length_error("Q4.2 execution capacity exceeded");
    }
    for (std::size_t left = 0; left < ranges.size(); ++left)
      for (std::size_t right = left + 1; right < ranges.size(); ++right)
        if (conflicts(ranges[left], ranges[right]))
          throw std::invalid_argument("Q4.2 physical access ranges conflict");
    for (const auto live_slot : live_operations) {
      const auto &operation = active_operations[live_slot];
      if (ordered_composition_identity &&
          operation.ordered_composition_identity ==
              ordered_composition_identity)
        continue;
      for (std::size_t live_index = 0;
           live_index < operation.ranges.size(); ++live_index)
        for (std::size_t candidate_index = 0;
             candidate_index < ranges.size(); ++candidate_index) {
          const auto &live = operation.ranges[live_index];
          const auto &candidate = ranges[candidate_index];
          if (conflicts(live, candidate)) {
            std::fprintf(stderr,
                         "Q4.2 live range conflict: domain=%u storage=%llu "
                         "live=%zu+%zu write=%d candidate=%zu+%zu write=%d "
                         "live_range=%zu candidate_range=%zu "
                         "live_order=%llu candidate_order=%llu "
                         "live_weight=%llu candidate_weight=%llu "
                         "live_semantic=%u candidate_semantic=%u "
                         "live_request=%llu candidate_request=%llu "
                         "live_layer=%lld candidate_layer=%lld "
                         "live_bank=%u candidate_bank=%u\n",
                         static_cast<unsigned>(live.domain),
                         static_cast<unsigned long long>(live.storage_identity),
                         live.offset, live.bytes, live.write, candidate.offset,
                         candidate.bytes, candidate.write, live_index,
                         candidate_index,
                         static_cast<unsigned long long>(
                             operation.ordered_composition_identity),
                         static_cast<unsigned long long>(
                             ordered_composition_identity),
                         static_cast<unsigned long long>(
                             operation.diagnostic_weight_identity),
                         static_cast<unsigned long long>(
                             diagnostic_weight_identity),
                         operation.diagnostic_semantic, diagnostic_semantic,
                         static_cast<unsigned long long>(
                             operation.correlation.request_identity),
                         static_cast<unsigned long long>(
                             correlation.request_identity),
                         static_cast<long long>(operation.correlation.layer),
                         static_cast<long long>(correlation.layer),
                         operation.diagnostic_core_bank, diagnostic_core_bank);
            throw std::invalid_argument(
                "Q4.2 live physical access ranges conflict");
          }
        }
    }
    if (free_operations.empty())
      admitted_fault();
    std::pop_heap(free_operations.data(),
                  free_operations.data() + free_operations.size(),
                  std::greater<std::size_t>{});
    const auto slot_index = free_operations.back();
    free_operations.pop_back();
    auto *slot = &active_operations[slot_index];
    *slot = {};
    slot->ranges = std::move(ranges);
    slot->ordered_composition_identity = ordered_composition_identity;
    slot->diagnostic_weight_identity = diagnostic_weight_identity;
    slot->diagnostic_semantic = diagnostic_semantic;
    slot->diagnostic_core_bank = diagnostic_core_bank;
    slot->correlation = correlation;
    slot->active = true;
    slot->live_index = live_operations.size();
    live_operations.push_back(slot_index);
    snapshot.operations += demand.operations;
    snapshot.descriptors += demand.descriptors;
    snapshot.transfers += demand.transfers;
    snapshot.transient_device_bytes += demand.transient_device_bytes;
    return slot_index;
  }

  // Caller holds mutex and has validated the live slot. Retire only after
  // its prior completion/rollback boundary; indices do not alter resource lifetime.
  // O(R + log C) normally; Debug standard-library heap preconditions scan
  // O(C). Release ranges, swap-remove occupancy, return lowest-free index.
  void retire_operation(std::size_t slot) noexcept {
    const auto index = active_operations[slot].live_index;
    const auto moved = live_operations.back();
    live_operations[index] = moved;
    active_operations[moved].live_index = index;
    live_operations.pop_back();
    active_operations[slot] = {};
    free_operations.push_back(slot);
    std::push_heap(free_operations.data(),
                   free_operations.data() + free_operations.size(),
                   std::greater<std::size_t>{});
  }

  void release(const QuantizedVulkanGemmLimits &demand,
               QuantizedVulkanGemmOutcome outcome, std::size_t output_slot,
               bool int8_input) noexcept {
    std::lock_guard lock(mutex);
    if (snapshot.operations < demand.operations ||
        snapshot.descriptors < demand.descriptors ||
        snapshot.transfers < demand.transfers ||
        snapshot.transient_device_bytes < demand.transient_device_bytes ||
        output_slot >= active_operations.size() ||
        !active_operations[output_slot].active)
      admitted_fault();
    retire_operation(output_slot);
    snapshot.operations -= demand.operations;
    snapshot.descriptors -= demand.descriptors;
    snapshot.transfers -= demand.transfers;
    snapshot.transient_device_bytes -= demand.transient_device_bytes;
    if (outcome == QuantizedVulkanGemmOutcome::Published) {
      ++snapshot.published;
      if (int8_input)
        ++snapshot.int8_input_published;
    } else
      ++snapshot.cancelled;
  }

  void rollback(const QuantizedVulkanGemmLimits &demand,
                std::size_t output_slot) noexcept {
    std::lock_guard lock(mutex);
    if (snapshot.operations < demand.operations ||
        snapshot.descriptors < demand.descriptors ||
        snapshot.transfers < demand.transfers ||
        snapshot.transient_device_bytes < demand.transient_device_bytes ||
        output_slot >= active_operations.size() ||
        !active_operations[output_slot].active)
      admitted_fault();
    retire_operation(output_slot);
    snapshot.operations -= demand.operations;
    snapshot.descriptors -= demand.descriptors;
    snapshot.transfers -= demand.transfers;
    snapshot.transient_device_bytes -= demand.transient_device_bytes;
  }

  void acknowledge() noexcept {
    std::lock_guard lock(mutex);
    ++snapshot.acknowledged;
  }

  bool accepting() const noexcept {
    std::lock_guard lock(mutex);
    return snapshot.accepting;
  }

  bool claim_publication(
      QuantizedVulkanGemmCancellation::Control &control) noexcept {
    std::lock_guard lock(mutex);
    return snapshot.accepting && control.claim_publication();
  }
};

namespace {

ReservationGuard::~ReservationGuard() {
  if (active)
    state->rollback(demand, output_slot);
}

} // namespace

struct PreparedQuantizedVulkanGemm::Impl {
  struct PendingCopy {
    vk::Buffer source;
    vk::Buffer destination;
    vk::BufferCopy region;
    std::uint64_t source_storage_identity = 0;
    std::uint64_t destination_storage_identity = 0;

    bool operator==(const PendingCopy &) const = default;
  };

  enum class State { Prepared, Suspended, Submitted, Settled, Reusable };
  std::shared_ptr<QuantizedVulkanGemmAuthority::State> owner;
  QuantizedVulkanGemmLimits demand;
  std::size_t output_slot = 0;
  std::shared_ptr<VulkanRuntime> runtime;
  std::shared_ptr<QuantizedVulkanGemmCancellation::Control> control;
  std::shared_ptr<QuantizedVulkanGemmCompletionRoute> completion_route;
  QuantizedVulkanGemmTestControl *test_control = nullptr;
  std::uint64_t operation_identity = 0;
  QuantizedVulkanSourceAuthority source;
  QuantizedVulkanResidentAuthority resident_weight;
  QuantizedVulkanCompleteMVariantAuthority variant;
  VulkanActivationKernelBinding activation;
  // The probe's query-pool lifetime follows this prepared scratch command.
  std::shared_ptr<const QuantizedVulkanProbeInterval> probe_interval;
  std::array<std::shared_ptr<TensorStorage>, kMaximumDescriptorCount>
      retained_storage;
  std::array<VulkanDeviceBuffer, kMaximumDescriptorCount> retained_buffers;
  std::array<std::uint64_t, kMaximumDescriptorCount>
      descriptor_storage_identities{};
  std::array<std::size_t, kMaximumDescriptorCount> descriptor_offsets{};
  std::array<std::size_t, kMaximumDescriptorCount> descriptor_bytes{};
  // Validated member views pin allocator-backed ranges through gather/scatter.
  // Their physical metadata can survive settlement, but semantic leases cannot.
  std::vector<std::pair<DeviceBinding, DeviceBinding>> member_bindings;
  std::vector<PendingCopy> pre_copies;
  std::vector<PendingCopy> post_copies;
  std::array<PreparedVulkanTransfer, 4> transfers;
  std::size_t pre_transfer_count = 0;
  // Only independent mapped/mixed transfers need command-list scratch.
  // Covering-only staged copies first-encode directly in the compute command.
  std::vector<vk::CommandBuffer> transfer_command_scratch;
  bool composed_host_transfers = false;
  bool output_transfer = false;
  std::shared_ptr<const VulkanComputePipelineResources> pipeline;
  std::optional<FixedProjectionPushConstants> fixed_projection_push;
  std::size_t fixed_projection_push_bytes = 0;
  // The existing physical claim and command retain the exact current frame;
  // this is not another parameter pool or a reusable request authority.
  std::optional<VulkanBufferSlice> invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_argument_root;
  std::optional<vk::DeviceAddress> primary_invocation_frame;
  // Q8ACT1 retains the original floating input and its GEMM-local scratch
  // across the single command/fence; the second descriptor set never aliases
  // the GEMM input binding before the conversion barrier.
  // The consumer's packed source is distinct from logical member sources
  // retained for a deferred gather. Publication always follows this binding.
  DeviceBinding compute_input;
  DeviceBinding q8_original_input;
  DeviceBinding q8_scratch;
  DeviceBinding silu_gate;
  DeviceBinding silu_up;
  std::array<DeviceBinding, 2> fused_conversion_sources;
  DeviceBinding device_active_row_counts;
  std::optional<std::array<std::uint32_t, 4>> device_active_row_push;
  std::optional<std::array<std::uint32_t, 2>> palette_push;
  std::shared_ptr<const VulkanComputePipelineResources> q8_conversion_pipeline;
  PreparedVulkanDispatch q8_conversion_dispatch;
  QuantizedVulkanConversionPushConstants q8_conversion_push{};
  std::optional<FixedConversionPushConstants> q8_fixed_conversion_push;
  bool q8_selected = false;
  std::uint64_t ordered_composition_identity = 0;
  std::optional<std::size_t> ordered_composition_scratch_slot;
  bool serial_converted_input = false;
  // A graph-owned fence keeps every adjacent consumer in one aggregate
  // command and can rely on that consumer's dependency. An independently
  // submitted command must publish its final shader write at its own tail so
  // later command-buffer consumers cannot observe an unwritten activation.
  bool evaluation_owned_fence = false;
  // A nonzero offset identifies the appended test-only canonical integer dots
  // inside q8_scratch; ordinary operations retain only converted input bytes.
  std::size_t q8_integer_partial_offset = 0;
  VulkanCommandBufferLease command;
  // Deferred members and host bridges reserve resources without a throwaway
  // encoding; the selected physical command is first recorded at execution.
  bool command_encoded = false;
  bool keep_physical_for_reuse = false;
  VulkanFenceLease fence;
  // Retains the exact queue prefix proving compute and composed copies settled.
  VulkanQueueSubmissionIdentity queue_submission;
  PreparedVulkanDispatch dispatch;
  PreparedVulkanCopyTiming pre_copy_timing;
  PreparedVulkanCopyTiming post_copy_timing;
  PreparedVulkanCopyTiming deferred_batch_pre_copy_timing;
  PreparedVulkanCopyTiming deferred_batch_post_copy_timing;
  PushConstants push;
  QuantizedVulkanGemmObservation observation;
  DeviceBinding logical_input;
  DeviceBinding logical_bias;
  DeviceBinding logical_output;
  std::size_t logical_rows = 0;
  std::size_t logical_k = 0;
  std::size_t logical_n = 0;
  std::size_t input_row_stride = 0;
  std::size_t output_row_stride = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
  std::size_t combined_row_begin = 0;
  std::size_t combined_input_offset = 0;
  std::size_t combined_output_offset = 0;
  std::size_t combined_input_bytes = 0;
  std::size_t combined_output_bytes = 0;
  bool has_bias = false;
  QuantizedVulkanDeferredBatchRole deferred_batch_role =
      QuantizedVulkanDeferredBatchRole::None;
  QuantizedVulkanDeferredBatchCompatibilityIdentity
      deferred_batch_compatibility_identity;
  std::size_t input_descriptor = 0;
  std::optional<std::size_t> vector_input_descriptor;
  std::size_t output_descriptor = 0;
  std::shared_ptr<const DeferredVariantTable> batch_table;
  std::unique_ptr<Impl> combined_next;
  std::size_t combined_member_count = 1;
  // One logical GEMM may own several disjoint physical M tiles. Each tile
  // retains its own admission and descriptors, but all bodies use the first
  // command/fence and only the first tile publishes the parent route.
  std::vector<std::unique_ptr<Impl>> row_tiles;
  State state = State::Prepared;
  QuantizedVulkanGemmOutcome settled_outcome =
      QuantizedVulkanGemmOutcome::Cancelled;

  template <class Callback> void for_each_row_tile(Callback &&callback) {
    callback(*this);
    for (auto &tile : row_tiles)
      callback(*tile);
  }

  template <class Callback> void for_each_row_tile(Callback &&callback) const {
    callback(*this);
    for (const auto &tile : row_tiles)
      callback(*tile);
  }

  // Releases every diagnostic record reserved for a command that will not be
  // submitted; callers retain their separate operation-settlement authority.
  void cancel_device_records_before_submission() noexcept {
    if (pre_copy_timing)
      pre_copy_timing.cancel_before_submission();
    dispatch.cancel_before_submission();
    if (q8_conversion_dispatch)
      q8_conversion_dispatch.cancel_before_submission();
    if (post_copy_timing)
      post_copy_timing.cancel_before_submission();
    if (deferred_batch_pre_copy_timing)
      deferred_batch_pre_copy_timing.cancel_before_submission();
    if (deferred_batch_post_copy_timing)
      deferred_batch_post_copy_timing.cancel_before_submission();
    for (auto &tile : row_tiles)
      tile->cancel_device_records_before_submission();
  }

  // Captured commands retain immutable exact barrier ranges, separately from
  // descriptor windows and current semantic owners. Capture and replay guards
  // use the same projection of the actual recorded dependencies.
  bool fixed_current_operand_command() const noexcept {
    return fixed_projection_push && invocation_arguments &&
           (!q8_selected || q8_fixed_conversion_push) &&
           !observation.fused_silu_int16_input &&
           combined_member_count == 1 && pre_copies.empty() &&
           post_copies.empty();
  }
  std::optional<vk::DescriptorBufferInfo>
  recorded_argument_dependency() const noexcept {
    if (!invocation_arguments)
      return std::nullopt;
    const auto &bank = invocation_argument_root ? *invocation_argument_root
                                                : *invocation_arguments;
    return vk::DescriptorBufferInfo(bank.buffer.buffer(), bank.offset_bytes,
                                    bank.size_bytes);
  }
  std::optional<vk::DescriptorBufferInfo>
  recorded_input_dependency() const noexcept {
    if (!invocation_arguments)
      return std::nullopt;
    if (fixed_current_operand_command())
      return std::nullopt;
    if (q8_selected)
      return q8_fixed_conversion_push
                 ? std::optional<vk::DescriptorBufferInfo>(
                       vk::DescriptorBufferInfo(q8_original_input.buffer.buffer(),
                                                0, q8_original_input.buffer.size()))
                 : std::nullopt;
    return vk::DescriptorBufferInfo(compute_input.buffer.buffer(), 0,
                                    compute_input.buffer.size());
  }
  std::optional<vk::DescriptorBufferInfo>
  recorded_count_dependency() const noexcept {
    if (!device_active_row_push || fixed_current_operand_command())
      return std::nullopt;
    return vk::DescriptorBufferInfo(device_active_row_counts.buffer.buffer(),
                                    device_active_row_counts.offset,
                                    device_active_row_counts.bytes);
  }
  std::optional<std::array<vk::DescriptorBufferInfo, 2>>
  recorded_fused_sources() const noexcept {
    if (!observation.fused_silu_int16_input)
      return std::nullopt;
    return std::array{
        vk::DescriptorBufferInfo(fused_conversion_sources[0].buffer.buffer(),
                                 fused_conversion_sources[0].offset,
                                 fused_conversion_sources[0].bytes),
        vk::DescriptorBufferInfo(fused_conversion_sources[1].buffer.buffer(),
                                 fused_conversion_sources[1].offset,
                                 fused_conversion_sources[1].bytes)};
  }

  vk::DescriptorBufferInfo recorded_conversion_dependency() const noexcept {
    if (fixed_current_operand_command())
      return {};
    return {q8_scratch.buffer.buffer(), 0, q8_scratch.buffer.size()};
  }

  // Every physical tile was encoded into the same ordered command, so one
  // exact queue prefix governs all query and conversion authorities.
  void mark_tile_records_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept {
    for_each_row_tile([&](Impl &tile) {
      if (tile.pre_copy_timing)
        tile.pre_copy_timing.mark_submitted(&submission);
      tile.dispatch.mark_submitted(&submission);
      if (tile.q8_conversion_dispatch)
        tile.q8_conversion_dispatch.mark_submitted(&submission);
      if (tile.post_copy_timing)
        tile.post_copy_timing.mark_submitted(&submission);
      tile.state = State::Submitted;
      if (tile.test_control && tile.test_control->after_submit)
        tile.test_control->after_submit(tile.test_control->context);
    });
  }

  // Query claims retire only after the covering fence has completed.
  void consume_tile_records_after_completion() noexcept {
    for_each_row_tile([](Impl &tile) {
      if (tile.pre_copy_timing)
        tile.pre_copy_timing.consume_after_completion();
      tile.dispatch.consume_after_completion();
      if (tile.q8_conversion_dispatch)
        tile.q8_conversion_dispatch.consume_after_completion();
      if (tile.post_copy_timing)
        tile.post_copy_timing.consume_after_completion();
    });
  }

  // Captures converter and consumer evidence only after the covering fence.
  // Caller storage is fixed, but a device-local download may allocate transfer
  // resources and wait idle; this path therefore cannot support timing claims.
  void capture_int8_input_for_test() const {
    if (!test_control || test_control->converted_input_readback.empty())
      return;
    q8_original_input.buffer.download(
        test_control->original_input_readback.data(),
        test_control->original_input_readback.size(), q8_original_input.offset);
    q8_scratch.buffer.download(test_control->converted_input_readback.data(),
                               test_control->converted_input_readback.size(),
                               q8_scratch.offset);
    if (!test_control->consumer_integer_partials_readback.empty())
      q8_scratch.buffer.download(
          test_control->consumer_integer_partials_readback.data(),
          test_control->consumer_integer_partials_readback.size(),
          checked_add(q8_scratch.offset, q8_integer_partial_offset,
                      "KVR1.1 integer-partial readback offset overflows"));
  }

  // Borrows the private bridge authorities into caller-owned pointer scratch.
  // No independent transfer cancellation escapes the prepared GEMM owner.
  std::span<PreparedVulkanTransfer *>
  host_transfer_batch(std::array<PreparedVulkanTransfer *, 4> &pointers,
                      bool include_output) noexcept {
    const auto count = pre_transfer_count + (include_output && output_transfer);
    for (std::size_t index = 0; index < count; ++index)
      pointers[index] = &transfers[index];
    return {pointers.data(), count};
  }

  // Counts the compute/copy authorities covered by this command's exact
  // queue prefix; mapped transfers retain their independent completion.
  std::size_t covered_operation_count() const noexcept {
    auto count =
        std::size_t{1} + static_cast<std::size_t>(!!pre_copy_timing) +
        static_cast<std::size_t>(!!post_copy_timing) +
        (composed_host_transfers ? pre_transfer_count + output_transfer : 0);
    for (const auto &tile : row_tiles)
      count += tile->covered_operation_count();
    return count;
  }

  // Settles independent uploads with one existing transfer batch and retires
  // every successful authority, including successful peers of cancellation.
  PreparedVulkanTransferOutcome execute_pre_uploads() noexcept {
    if (!pre_transfer_count)
      return PreparedVulkanTransferOutcome::Success;
    std::array<PreparedVulkanTransfer *, 4> batch{};
    const auto uploads = host_transfer_batch(batch, false);
    const auto outcome = pre_transfer_count == 1
                             ? transfers[0].execute()
                             : PreparedVulkanTransfer::execute_batch(
                                   uploads, transfer_command_scratch);
    for (auto *transfer : uploads)
      if (transfer->state() == PreparedVulkanTransferState::Completed)
        transfer->take_completion().acknowledge();
    return outcome;
  }

  // First-encodes uploads or the output copy at the appropriate side of the
  // unchanged compute body. Only covered completion can publish D2H host bytes.
  void encode_staged_host_copies(vk::CommandBuffer compute,
                                 bool uploads) noexcept {
    std::array<PreparedVulkanTransfer *, 4> pointers{};
    auto *output = &transfers[pre_transfer_count];
    const auto batch = uploads ? host_transfer_batch(pointers, false)
                               : std::span<PreparedVulkanTransfer *>(
                                     &output, output_transfer ? 1 : 0);
    if (PreparedVulkanTransfer::encode_composed_batch_commands(
            batch, runtime->runtime_identity(), compute) !=
        PreparedVulkanTransferOutcome::Success)
      admitted_fault();
  }

  // Pins every private copy to the same exact compute-fence prefix.
  void mark_staged_host_commands_submitted() noexcept {
    std::array<PreparedVulkanTransfer *, 4> pointers{};
    PreparedVulkanTransfer::mark_composed_batch_submitted(
        host_transfer_batch(pointers, true), queue_submission);
  }

  // Retires staged copies without another wait. Cancellation drains the D2H
  // into private staging but prevents its host publication; successful upload
  // peers are acknowledged in either disposition.
  void complete_staged_host_transfers(
      const VulkanQueueCompletionAuthority &completion, bool publish) noexcept {
    if (output_transfer && !publish)
      transfers[pre_transfer_count].request_cancel();
    std::array<PreparedVulkanTransfer *, 4> pointers{};
    const auto bridges = host_transfer_batch(pointers, true);
    const auto outcome =
        PreparedVulkanTransfer::complete_submitted_batch_covered(
            bridges, completion, ExecutionDiagnosticFenceRole::QuantizedGemm);
    for (auto *transfer : bridges)
      if (transfer->state() == PreparedVulkanTransferState::Completed)
        transfer->take_completion().acknowledge();
    const auto expected = output_transfer && !publish
                              ? PreparedVulkanTransferOutcome::Cancelled
                              : PreparedVulkanTransferOutcome::Success;
    if (outcome != expected)
      admitted_fault();
  }

  // One inventory describes current invocation views for both semantic
  // retirement and reader inspection. Physical buffers may survive these
  // views only when the original command owner is kept for reuse.
  template <class Self> static auto current_bindings(Self &self) noexcept {
    return std::array{&self.compute_input,
                      &self.q8_original_input,
                      &self.q8_scratch,
                      &self.logical_input,
                      &self.logical_bias,
                      &self.logical_output,
                      &self.silu_gate,
                      &self.silu_up,
                      &self.device_active_row_counts,
                      &self.fused_conversion_sources[0],
                      &self.fused_conversion_sources[1]};
  }

  void settle(QuantizedVulkanGemmOutcome outcome) noexcept {
    if (state == State::Settled)
      admitted_fault();
    control->settle(outcome);
    // Cached and uncached objects both outlive their logical settlement.
    // Return semantic range leases before publishing operation capacity; the
    // next invocation may start from that publication before this object dies.
    // VulkanDeviceBuffer keeps physical command metadata alive independently.
    for (auto &storage : retained_storage)
      storage.reset();
    for (auto *binding : current_bindings(*this))
      binding->storage.reset();
    if (keep_physical_for_reuse) {
      if (invocation_arguments)
        invocation_arguments->retained_storage.reset();
      if (invocation_argument_root)
        invocation_argument_root->retained_storage.reset();
    } else {
      invocation_arguments.reset();
      invocation_argument_root.reset();
    }
    device_active_row_counts.storage.reset();
    for (auto &[input, output] : member_bindings) {
      input.storage.reset();
      output.storage.reset();
    }
    owner->release(demand, outcome, output_slot,
                   observation.q8act1_converted_input);
    state = State::Settled;
    settled_outcome = outcome;
    auto route = completion_route;
    completion_route.reset();
    route->complete(operation_identity, outcome);
    owner->acknowledge();
  }

  // Returns whether any logical member lost publication authority.
  bool combined_cancelled() const noexcept {
    for (auto *member = this; member; member = member->combined_next.get())
      if (member->control->cancelled() || !member->owner->accepting())
        return true;
    for (const auto &tile : row_tiles)
      if (tile->combined_cancelled())
        return true;
    return false;
  }

  // Claims every logical publication before any route is delivered.
  bool claim_combined_publication() noexcept {
    std::array<QuantizedVulkanGemmCancellation::Control *, 32> claimed{};
    std::size_t claimed_count = 0;
    for (auto *member = this; member; member = member->combined_next.get()) {
      if (!member->owner->claim_publication(*member->control)) {
        while (claimed_count)
          claimed[--claimed_count]->rollback_publication();
        return false;
      }
      if (claimed_count == claimed.size())
        admitted_fault();
      claimed[claimed_count++] = member->control.get();
    }
    std::size_t claimed_tiles = 0;
    for (const auto &tile : row_tiles) {
      if (!tile->control->claim_publication()) {
        while (claimed_tiles)
          row_tiles[--claimed_tiles]->control->rollback_publication();
        while (claimed_count)
          claimed[--claimed_count]->rollback_publication();
        return false;
      }
      ++claimed_tiles;
    }
    return true;
  }

  // Settles every retained logical operation through its original owner and
  // route after the one replacement physical command reaches a final outcome.
  void settle_combined(QuantizedVulkanGemmOutcome outcome) noexcept {
    // Internal tiles settle before the sole public route on this root.
    for (auto &tile : row_tiles)
      tile->settle_combined(outcome);
    for (auto *member = this; member; member = member->combined_next.get())
      member->settle(outcome);
  }

  // Current gather ranges and producer dependencies belong outside the
  // reusable compute interval. Preserve the selected physical member order.
  void encode_inputs(vk::CommandBuffer value, bool replay, bool retained) {
    // The frame belongs to this invocation; only the shared root is replaced.
    // Publication precedes conversion and GEMM, including retained replay.
    if (primary_invocation_frame) {
      const std::array frame{*primary_invocation_frame};
      auto root = *invocation_argument_root;
      root.size_bytes = sizeof(vk::DeviceAddress);
      record_vulkan_invocation_roots(
          value, root, std::as_bytes(std::span(frame)));
    }
    // A deferred batch gathers request-local inputs before dispatch.  Those
    // inputs may be the scatter destination of the preceding packed stage or
    // the output of a preceding shader, so make that production visible to
    // transfer reads before issuing any gather copies.
    if (combined_member_count > 1 || !pre_copies.empty()) {
      const vk::MemoryBarrier producer_to_gather(
          vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite,
          vk::AccessFlagBits::eTransferRead |
              vk::AccessFlagBits::eTransferWrite);
      value.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                                vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eTransfer, {},
                            producer_to_gather, {}, {});
      observation.producer_to_gather_barrier = true;
    }
    if (pre_copy_timing) {
      if (retained)
        pre_copy_timing.adopt_retained_encoding();
      else if (replay)
        pre_copy_timing.replay_begin(value);
      else
        pre_copy_timing.encode_begin(value);
    }
    if (combined_member_count > 1) {
      for (auto *member = this; member; member = member->combined_next.get()) {
        if (observation.fused_silu_int16_input) {
          const vk::BufferCopy gate_copy(member->silu_gate.offset,
                                         member->combined_input_offset,
                                         member->combined_input_bytes);
          value.copyBuffer(member->silu_gate.buffer.buffer(),
                           q8_original_input.buffer.buffer(), gate_copy);
          // Gate and up use the same packed row displacement, but their
          // caller-owned buffer views can start at different offsets. The up
          // plane temporarily occupies output, before GEMM overwrites it.
          const auto up_offset =
              fused_conversion_sources[1].offset +
              (member->combined_input_offset - q8_original_input.offset);
          const vk::BufferCopy up_copy(member->silu_up.offset, up_offset,
                                       member->combined_input_bytes);
          value.copyBuffer(member->silu_up.buffer.buffer(),
                           retained_buffers[output_descriptor].buffer(),
                           up_copy);
        } else {
          const vk::BufferCopy copy(member->logical_input.offset,
                                    member->combined_input_offset,
                                    member->combined_input_bytes);
          value.copyBuffer(member->logical_input.buffer.buffer(),
                           q8_selected
                               ? q8_original_input.buffer.buffer()
                               : retained_buffers[input_descriptor].buffer(),
                           copy);
        }
      }
    } else {
      for (const auto &copy : pre_copies)
        value.copyBuffer(copy.source, copy.destination, copy.region);
    }
    if (pre_copy_timing && !retained) {
      if (replay)
        pre_copy_timing.replay_end(value);
      else
        pre_copy_timing.encode_end(value);
    }
    // CPU preparation publishes mapped writes before queue submission. These
    // dependencies describe GPU data producers, separately from descriptor
    // windows and the host-coherent current argument frame.
    if (!observation.q8act1_reused_converted_input) {
      const auto publish_current_input = [&] {
        const vk::MemoryBarrier producer_to_compute(
            vk::AccessFlagBits::eTransferWrite |
                vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite);
        value.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                                  vk::PipelineStageFlagBits::eComputeShader,
                              vk::PipelineStageFlagBits::eComputeShader, {},
                              producer_to_compute, {}, {});
      };
      const auto publish_input = [&](vk::Buffer buffer, vk::DeviceSize offset,
                                     vk::DeviceSize bytes) {
        const vk::BufferMemoryBarrier producer_to_compute(
            vk::AccessFlagBits::eTransferWrite |
                vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, buffer, offset,
            bytes);
        value.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                                  vk::PipelineStageFlagBits::eComputeShader,
                              vk::PipelineStageFlagBits::eComputeShader, {}, {},
                              producer_to_compute, {});
      };
      if (fixed_current_operand_command()) {
        // The selected physical address comes from the current argument bank.
        // A recorded buffer barrier would pin the preceding invocation's
        // address and force command reconstruction on every replacement.
        publish_current_input();
      } else if (observation.fused_silu_int16_input) {
        for (const auto &source : fused_conversion_sources)
          publish_input(source.buffer.buffer(), source.offset, source.bytes);
      } else if (q8_selected) {
        // BDA input dependencies cover the same complete backing as before.
        publish_input(q8_original_input.buffer.buffer(), 0,
                      q8_original_input.buffer.size());
      } else {
        publish_input(compute_input.buffer.buffer(), 0,
                      compute_input.buffer.size());
      }
      if (device_active_row_push && !fixed_current_operand_command())
        publish_input(device_active_row_counts.buffer.buffer(),
                      device_active_row_counts.offset,
                      device_active_row_counts.bytes);
    }
  }

  // The same selected bindings serve inline recording and query-free
  // compute secondaries; current copies and dependencies belong to the primary.
  void bind_input_conversion(vk::CommandBuffer value) {
    value.bindPipeline(vk::PipelineBindPoint::eCompute,
                       q8_conversion_pipeline->pipeline());
    value.pushConstants(q8_conversion_pipeline->pipeline_layout(),
                        vk::ShaderStageFlagBits::eCompute, 0,
                        sizeof(FixedConversionPushConstants),
                        &*q8_fixed_conversion_push);
  }

  void synchronize_converted_input(vk::CommandBuffer value) {
    // Publish packed words to the next GEMM. A shared range uses the same
    // dependency before its next conversion to order the previous reads.
    const auto scratch_window = recorded_conversion_dependency();
    if (fixed_current_operand_command()) {
      const vk::MemoryBarrier dependency(
          vk::AccessFlagBits::eShaderRead |
              vk::AccessFlagBits::eShaderWrite,
          vk::AccessFlagBits::eShaderRead |
              vk::AccessFlagBits::eShaderWrite);
      value.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eComputeShader, {},
                            dependency, {}, {});
    } else {
      const vk::BufferMemoryBarrier dependency(
          vk::AccessFlagBits::eShaderRead |
              vk::AccessFlagBits::eShaderWrite,
          vk::AccessFlagBits::eShaderRead |
              vk::AccessFlagBits::eShaderWrite,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          scratch_window.buffer, scratch_window.offset,
          scratch_window.range);
      value.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eComputeShader, {},
                            {}, dependency, {});
    }
  }

  void bind_projection(vk::CommandBuffer value) {
    value.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline());
    value.pushConstants(pipeline->pipeline_layout(),
                        vk::ShaderStageFlagBits::eCompute, 0,
                        fixed_projection_push_bytes, &*fixed_projection_push);
    if (palette_push)
      value.pushConstants(pipeline->pipeline_layout(),
                          vk::ShaderStageFlagBits::eCompute,
                          fixed_projection_push
                              ? sizeof(push) +
                                    3 * sizeof(VulkanBufferInvocationAddress)
                              : sizeof(push),
                          sizeof(*palette_push), palette_push->data());
    if (device_active_row_push)
      value.pushConstants(pipeline->pipeline_layout(),
                          vk::ShaderStageFlagBits::eCompute,
                          fixed_projection_push ? fixed_projection_push_bytes
                                                : sizeof(push),
                          sizeof(*device_active_row_push),
                          device_active_row_push->data());
  }

  void encode_compute(vk::CommandBuffer value, bool replay, bool retained) {
    if (q8_conversion_dispatch) {
      if (serial_converted_input)
        synchronize_converted_input(value);
      bind_input_conversion(value);
      if (retained)
        q8_conversion_dispatch.encode_retained(value);
      else if (replay)
        q8_conversion_dispatch.replay(value);
      else
        q8_conversion_dispatch.encode(value);
      synchronize_converted_input(value);
    }
    bind_projection(value);
    if (retained)
      dispatch.encode_retained(value);
    else if (replay)
      dispatch.replay(value);
    else
      dispatch.encode(value);
  }

  // Publish the interval and scatter to the current logical members. The
  // existing covering-fence contract decides whether publication is needed.
  void encode_outputs(vk::CommandBuffer value, bool replay, bool retained,
                      bool composed) {
    const bool publishes_to_transfer =
        combined_member_count > 1 || !post_copies.empty();
    if (publishes_to_transfer || !(composed && evaluation_owned_fence)) {
      // A scatter consumes this dispatch through transfer reads. Independently
      // fenced commands also publish their shader/transfer writes before fence
      // completion because their next consumer is not encoded here. A
      // copy-free operation may omit that dependency only while it is
      // actually encoded into the evaluation-owned aggregate. An aggregate
      // candidate that falls back to its standalone command must publish.
      const vk::MemoryBarrier compute_to_transfer(
          vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite,
          vk::AccessFlagBits::eTransferRead);
      value.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                                vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eTransfer, {},
                            compute_to_transfer, {}, {});
    }
    if (post_copy_timing) {
      if (retained)
        post_copy_timing.adopt_retained_encoding();
      else if (replay)
        post_copy_timing.replay_begin(value);
      else
        post_copy_timing.encode_begin(value);
    }
    if (combined_member_count > 1) {
      for (auto *member = this; member; member = member->combined_next.get()) {
        const vk::BufferCopy copy(member->combined_output_offset,
                                  member->logical_output.offset,
                                  member->combined_output_bytes);
        value.copyBuffer(retained_buffers[output_descriptor].buffer(),
                         member->logical_output.buffer.buffer(), copy);
      }
    } else {
      for (const auto &copy : post_copies)
        value.copyBuffer(copy.source, copy.destination, copy.region);
    }
    if (post_copy_timing && !retained) {
      if (replay)
        post_copy_timing.replay_end(value);
      else
        post_copy_timing.encode_end(value);
    }
  }

  void encode_command_body(vk::CommandBuffer value, bool replay, bool retained,
                           bool composed) {
    if (test_control && test_control->during_command_pool_access)
      test_control->during_command_pool_access(test_control->context);
    encode_inputs(value, replay, retained);
    encode_compute(value, replay, retained);
    encode_outputs(value, replay, retained, composed);
  }

  // Encodes the sole retained command. Staged host bytes are read here at
  // submit, not during prepare; copies keep their own query/publication state.
  void encode_command(vk::CommandBuffer value) {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    value.begin(vk::CommandBufferBeginInfo(
        keep_physical_for_reuse
            ? vk::CommandBufferUsageFlags{}
            : vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    if (probe_interval) {
      const auto pool = **probe_interval->queries;
      const auto first = probe_interval->first;
      value.resetQueryPool(pool, first, 2);
      for (const auto &slice : probe_interval->initialize)
        value.fillBuffer(slice.buffer.buffer(), slice.offset_bytes,
                         slice.size_bytes, 0);
      // The preceding command has the same output and conversion ranges.
      // Finish its reads and writes before starting this interval. Include
      // device initialization, but never time it as part of a kernel.
      const vk::MemoryBarrier reuse(
          vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite,
          vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
      value.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                            vk::PipelineStageFlagBits::eComputeShader, {},
                            reuse, {}, {});
      for_each_row_tile([&](Impl &tile) {
        tile.encode_inputs(value, false, false);
      });
      value.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, pool, first);
      for_each_row_tile([&](Impl &tile) {
        tile.encode_compute(value, false, false);
      });
      value.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, pool, first + 1);
      for_each_row_tile([&](Impl &tile) {
        tile.encode_outputs(value, false, false, false);
      });
      value.end();
      command_encoded = true;
      return;
    }
    for_each_row_tile([&](Impl &tile) {
      if (tile.composed_host_transfers)
        tile.encode_staged_host_copies(value, true);
      tile.encode_command_body(value, tile.dispatch.has_encoding(),
                               keep_physical_for_reuse, false);
      if (tile.composed_host_transfers)
        tile.encode_staged_host_copies(value, false);
    });
    value.end();
    command_encoded = true;
  }

  // Records only a selected singleton/physical batch into its retained lease.
  // Resource preparation is complete; driver faults follow the resume boundary.
  void ensure_command() noexcept {
    if (command_encoded)
      return;
    try {
      if (test_control && test_control->before_command_pool_access)
        test_control->before_command_pool_access(test_control->context);
      auto access = command.acquire_host_access();
      encode_command(access.command_buffer());
    } catch (...) {
      admitted_fault();
    }
  }

  void abandon() noexcept {
    if (state != State::Prepared && state != State::Suspended)
      admitted_fault();
    for_each_row_tile([](Impl &tile) {
      for (auto &transfer : tile.transfers)
        if (transfer)
          transfer.request_cancel();
    });
    cancel_device_records_before_submission();
    settle_combined(QuantizedVulkanGemmOutcome::Cancelled);
  }
};

QuantizedVulkanGemmCancellation::QuantizedVulkanGemmCancellation(
    std::shared_ptr<Control> control) noexcept
    : control_(std::move(control)) {}

QuantizedVulkanGemmCancellation::operator bool() const noexcept {
  return static_cast<bool>(control_);
}

void QuantizedVulkanGemmCancellation::request_cancel() noexcept {
  if (control_) {
    auto expected = Control::State::Active;
    (void)control_->state.compare_exchange_strong(
        expected, Control::State::CancellationRequested,
        std::memory_order_acq_rel, std::memory_order_acquire);
  }
}

PreparedQuantizedVulkanGemm::PreparedQuantizedVulkanGemm() noexcept = default;
PreparedQuantizedVulkanGemm::PreparedQuantizedVulkanGemm(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedQuantizedVulkanGemm::PreparedQuantizedVulkanGemm(
    PreparedQuantizedVulkanGemm &&) noexcept = default;
PreparedQuantizedVulkanGemm &PreparedQuantizedVulkanGemm::operator=(
    PreparedQuantizedVulkanGemm &&other) noexcept {
  if (impl_ && impl_->state != Impl::State::Reusable)
    impl_->abandon();
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedQuantizedVulkanGemm::~PreparedQuantizedVulkanGemm() {
  if (impl_ && impl_->state != Impl::State::Reusable)
    impl_->abandon();
}
void PreparedQuantizedVulkanGemm::set_transformer_stage(
    VulkanTransformerStage stage) noexcept {
  if (!impl_ || (impl_->state != Impl::State::Prepared &&
                 impl_->state != Impl::State::Suspended))
    admitted_fault();
  const auto tag = [stage](Impl &value) {
    value.dispatch.set_transformer_stage(stage);
    if (value.q8_conversion_dispatch)
      value.q8_conversion_dispatch.set_transformer_stage(stage);
    if (value.pre_copy_timing)
      value.pre_copy_timing.set_transformer_stage(stage);
    if (value.post_copy_timing)
      value.post_copy_timing.set_transformer_stage(stage);
    if (value.deferred_batch_pre_copy_timing)
      value.deferred_batch_pre_copy_timing.set_transformer_stage(stage);
    if (value.deferred_batch_post_copy_timing)
      value.deferred_batch_post_copy_timing.set_transformer_stage(stage);
  };
  for (auto *current = impl_.get(); current;
       current = current->combined_next.get())
    current->for_each_row_tile(tag);
}
PreparedQuantizedVulkanGemm::operator bool() const noexcept {
  // Ordinary objects retain their presence-only observation: their immutable
  // construction choice does not require inspecting mutable execution state.
  return impl_ && (!impl_->keep_physical_for_reuse ||
                   impl_->state != Impl::State::Reusable);
}
bool PreparedQuantizedVulkanGemm::has_reusable_resources() const noexcept {
  return impl_ && impl_->keep_physical_for_reuse &&
         impl_->state == Impl::State::Reusable;
}
void PreparedQuantizedVulkanGemm::release_settled_resources() noexcept {
  if (!impl_ || impl_->state != Impl::State::Settled)
    admitted_fault();
  if (!impl_->keep_physical_for_reuse) {
    impl_.reset();
    return;
  }
  impl_->dispatch = {};
  impl_->q8_conversion_dispatch = {};
  impl_->control.reset();
  impl_->test_control = nullptr;
  impl_->queue_submission = {};
  impl_->state = Impl::State::Reusable;
}
const VulkanRecordedDispatch &
PreparedQuantizedVulkanGemm::record() const noexcept {
  if (!impl_)
    admitted_fault();
  return impl_->dispatch.record();
}
const QuantizedVulkanGemmObservation &
PreparedQuantizedVulkanGemm::observation() const noexcept {
  if (!impl_)
    admitted_fault();
  return impl_->observation;
}
QuantizedVulkanGemmCancellation
PreparedQuantizedVulkanGemm::cancellation_authority() const noexcept {
  return QuantizedVulkanGemmCancellation(impl_ ? impl_->control : nullptr);
}
void PreparedQuantizedVulkanGemm::request_cancel() noexcept {
  cancellation_authority().request_cancel();
}

bool PreparedQuantizedVulkanGemm::retains_storage(
    std::uint64_t storage_identity) const noexcept {
  if (!impl_ || !storage_identity)
    return false;
  const auto binding_retains = [&](const DeviceBinding &binding) {
    return (binding.storage &&
            binding.storage->storage_identity() == storage_identity) ||
           (binding.buffer.is_valid() &&
            binding.buffer.storage_identity() == storage_identity);
  };
  const auto retained_by = [&](const Impl &root) {
    for (auto *member = &root; member; member = member->combined_next.get())
      if (std::any_of(member->retained_buffers.begin(),
                      member->retained_buffers.end(),
                      [&](const auto &buffer) {
                        return buffer.is_valid() &&
                               buffer.storage_identity() == storage_identity;
                      }) ||
          (member->invocation_arguments &&
           member->invocation_arguments->retained_storage &&
           member->invocation_arguments->retained_storage->storage_identity() ==
               storage_identity) ||
          (member->invocation_argument_root &&
           (member->invocation_argument_root->buffer.storage_identity() ==
                storage_identity ||
            (member->invocation_argument_root->retained_storage &&
             member->invocation_argument_root->retained_storage
                     ->storage_identity() == storage_identity))) ||
          std::ranges::any_of(
              Impl::current_bindings(*member),
              [&](const auto *binding) { return binding_retains(*binding); }) ||
          std::any_of(member->retained_storage.begin(),
                      member->retained_storage.end(),
                      [&](const auto &storage) {
                        return storage &&
                               storage->storage_identity() == storage_identity;
                      }) ||
          std::any_of(member->member_bindings.begin(),
                      member->member_bindings.end(), [&](const auto &pair) {
                        return binding_retains(pair.first) ||
                               binding_retains(pair.second);
                      }))
        return true;
    return false;
  };
  if (retained_by(*impl_))
    return true;
  return std::any_of(impl_->row_tiles.begin(), impl_->row_tiles.end(),
                     [&](const auto &tile) { return retained_by(*tile); });
}

void PreparedQuantizedVulkanGemm::suspend_execution_authority() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  if (impl_->pre_copy_timing || impl_->post_copy_timing)
    admitted_fault();
  impl_->dispatch.defer_before_submission();
  if (impl_->q8_conversion_dispatch)
    impl_->q8_conversion_dispatch.defer_before_submission();
  if (impl_->deferred_batch_pre_copy_timing)
    impl_->deferred_batch_pre_copy_timing.defer_before_submission();
  if (impl_->deferred_batch_post_copy_timing)
    impl_->deferred_batch_post_copy_timing.defer_before_submission();
  try {
    if (impl_->command_encoded) {
      if (impl_->test_control &&
          impl_->test_control->before_command_pool_access)
        impl_->test_control->before_command_pool_access(
            impl_->test_control->context);
      auto access = impl_->command.acquire_host_access();
      if (impl_->test_control &&
          impl_->test_control->during_command_pool_access)
        impl_->test_control->during_command_pool_access(
            impl_->test_control->context);
      access.reset_command_buffer();
      impl_->command_encoded = false;
    }
  } catch (...) {
    admitted_fault();
  }
  impl_->state = Impl::State::Suspended;
  for (auto &tile : impl_->row_tiles) {
    if (tile->state != Impl::State::Prepared || tile->pre_copy_timing ||
        tile->post_copy_timing || tile->command_encoded)
      admitted_fault();
    tile->dispatch.defer_before_submission();
    if (tile->q8_conversion_dispatch)
      tile->q8_conversion_dispatch.defer_before_submission();
    tile->state = Impl::State::Suspended;
  }
}

void PreparedQuantizedVulkanGemm::resume_execution_authority() noexcept {
  if (!impl_ || impl_->state != Impl::State::Suspended)
    admitted_fault();
  try {
    if (impl_->pre_copy_timing) {
      if (!impl_->pre_copy_timing.resume_deferred())
        admitted_fault();
    } else if (impl_->deferred_batch_pre_copy_timing) {
      impl_->deferred_batch_pre_copy_timing.cancel_before_submission();
    }
    if (impl_->post_copy_timing) {
      if (!impl_->post_copy_timing.resume_deferred())
        admitted_fault();
    } else if (impl_->deferred_batch_post_copy_timing) {
      impl_->deferred_batch_post_copy_timing.cancel_before_submission();
    }
    impl_->deferred_batch_role = QuantizedVulkanDeferredBatchRole::None;
    impl_->deferred_batch_compatibility_identity = {};
    impl_->observation.deferred_batch_timestamp_query_pairs = 0;
    if (!impl_->dispatch.resume_deferred())
      admitted_fault();
    if (impl_->q8_conversion_dispatch) {
      if (impl_->q8_selected) {
        if (!impl_->q8_conversion_dispatch.resume_deferred())
          admitted_fault();
      } else {
        impl_->q8_conversion_dispatch.cancel_before_submission();
      }
    }
    for (auto &tile : impl_->row_tiles) {
      if (tile->state != Impl::State::Suspended ||
          !tile->dispatch.resume_deferred())
        admitted_fault();
      if (tile->q8_conversion_dispatch) {
        if (tile->q8_selected) {
          if (!tile->q8_conversion_dispatch.resume_deferred())
            admitted_fault();
        } else {
          tile->q8_conversion_dispatch.cancel_before_submission();
        }
      }
      tile->state = Impl::State::Prepared;
    }
    // Host copies must remain unsubmitted after semantic resume: cancellation
    // can still win before submit, and host input is not snapshotted here.
    if (!impl_->composed_host_transfers) {
      if (impl_->test_control &&
          impl_->test_control->before_command_pool_access)
        impl_->test_control->before_command_pool_access(
            impl_->test_control->context);
      auto access = impl_->command.acquire_host_access();
      impl_->encode_command(access.command_buffer());
    }
  } catch (...) {
    admitted_fault();
  }
  impl_->state = Impl::State::Prepared;
}

void PreparedQuantizedVulkanGemm::
    resume_execution_authority_for_secondary_recording() noexcept {
  if (!impl_ || impl_->state != Impl::State::Suspended)
    admitted_fault();
  try {
    if (impl_->pre_copy_timing) {
      if (!impl_->pre_copy_timing.resume_deferred())
        admitted_fault();
    } else if (impl_->deferred_batch_pre_copy_timing) {
      impl_->deferred_batch_pre_copy_timing.cancel_before_submission();
    }
    if (impl_->post_copy_timing) {
      if (!impl_->post_copy_timing.resume_deferred())
        admitted_fault();
    } else if (impl_->deferred_batch_post_copy_timing) {
      impl_->deferred_batch_post_copy_timing.cancel_before_submission();
    }
    impl_->deferred_batch_role = QuantizedVulkanDeferredBatchRole::None;
    impl_->deferred_batch_compatibility_identity = {};
    impl_->observation.deferred_batch_timestamp_query_pairs = 0;
    if (!impl_->dispatch.resume_deferred())
      admitted_fault();
    if (impl_->q8_conversion_dispatch) {
      if (impl_->q8_selected) {
        if (!impl_->q8_conversion_dispatch.resume_deferred())
          admitted_fault();
      } else {
        impl_->q8_conversion_dispatch.cancel_before_submission();
      }
    }
    for (auto &tile : impl_->row_tiles) {
      if (tile->state != Impl::State::Suspended ||
          !tile->dispatch.resume_deferred())
        admitted_fault();
      if (tile->q8_conversion_dispatch) {
        if (tile->q8_selected) {
          if (!tile->q8_conversion_dispatch.resume_deferred())
            admitted_fault();
        } else {
          tile->q8_conversion_dispatch.cancel_before_submission();
        }
      }
      tile->state = Impl::State::Prepared;
    }
  } catch (...) {
    admitted_fault();
  }
  impl_->state = Impl::State::Prepared;
}

void PreparedQuantizedVulkanGemm::form_deferred_batch(
    std::span<PreparedQuantizedVulkanGemm *> members,
    const TensorHandle &packed_input, const TensorHandle &packed_output,
    PreparedQuantizedVulkanGemm &physical) noexcept {
  if (physical || members.size() < 2 || members.size() > 32)
    admitted_fault();

  struct MemberPlan {
    std::size_t row_begin = 0;
    std::size_t input_offset = 0;
    std::size_t output_offset = 0;
    std::size_t input_bytes = 0;
    std::size_t output_bytes = 0;
  };
  std::array<MemberPlan, 32> plans{};
  auto *first = members.front() ? members.front()->impl_.get() : nullptr;
  if (!first || first->state != Impl::State::Suspended ||
      first->deferred_batch_role == QuantizedVulkanDeferredBatchRole::None ||
      !first->deferred_batch_compatibility_identity ||
      first->combined_member_count != 1 || first->logical_rows == 0 ||
      first->logical_k == 0 || first->logical_n == 0 ||
      first->input_row_stride != first->logical_k ||
      first->output_row_stride != first->logical_n)
    admitted_fault();

  // A fused FFN-down cohort keeps the same deferred-batch lifecycle, but its
  // two packed banks first gather gate and up. The converter consumes both,
  // materializes the product over the gate bank, and releases the up bank for
  // the following GEMM output before the ordinary member scatter.
  const bool fused_silu_batch = first->observation.fused_silu_int16_input;
  std::size_t total_rows = 0;
  // execution-unit indices identify request-local logical owners. They must
  // remain in the retained member records, but are not physical compatibility
  // authority: source/weight generation, operation selection, role, storage,
  // and geometry below prove that one stage can execute as a complete-M batch.
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index] ? members[index]->impl_.get() : nullptr;
    if (!member || member->state != Impl::State::Suspended ||
        member->deferred_batch_role != first->deferred_batch_role ||
        member->deferred_batch_compatibility_identity !=
            first->deferred_batch_compatibility_identity ||
        member->combined_member_count != 1 ||
        member->runtime != first->runtime ||
        !member->source.same_identity(first->source) ||
        member->resident_weight.destination_generation(0) !=
            first->resident_weight.destination_generation(0) ||
        member->logical_k != first->logical_k ||
        member->logical_n != first->logical_n ||
        member->input_row_stride != member->logical_k ||
        member->output_row_stride != member->logical_n ||
        member->n_begin != first->n_begin || member->n_end != first->n_end ||
        member->has_bias != first->has_bias ||
        member->logical_bias.storage_identity !=
            first->logical_bias.storage_identity ||
        member->logical_bias.offset != first->logical_bias.offset ||
        member->logical_bias.bytes != first->logical_bias.bytes ||
        member->activation != first->activation ||
        member->invocation_arguments.has_value() !=
            first->invocation_arguments.has_value() ||
        member->observation.fused_silu_int16_input != fused_silu_batch ||
        member->input_descriptor != first->input_descriptor ||
        member->vector_input_descriptor != first->vector_input_descriptor ||
        member->output_descriptor != first->output_descriptor)
      admitted_fault();
    const auto next_rows = checked::try_add(total_rows, member->logical_rows);
    if (!next_rows || next_rows.value() > 32)
      admitted_fault();
    const auto input_elements =
        checked::try_multiply(member->logical_rows, member->logical_k);
    const auto output_elements =
        checked::try_multiply(member->logical_rows, member->logical_n);
    const auto input_bytes =
        input_elements
            ? checked::try_multiply(input_elements.value(),
                                    first->activation.input_element_bytes)
            : checked::Result<std::size_t>::failure();
    const auto output_bytes =
        output_elements
            ? checked::try_multiply(output_elements.value(),
                                    first->activation.output_element_bytes)
            : checked::Result<std::size_t>::failure();
    const auto input_offset_elements =
        checked::try_multiply(total_rows, member->logical_k);
    const auto output_offset_elements =
        checked::try_multiply(total_rows, member->logical_n);
    const auto input_offset =
        input_offset_elements
            ? checked::try_multiply(input_offset_elements.value(),
                                    first->activation.input_element_bytes)
            : checked::Result<std::size_t>::failure();
    const auto output_offset =
        output_offset_elements
            ? checked::try_multiply(output_offset_elements.value(),
                                    first->activation.output_element_bytes)
            : checked::Result<std::size_t>::failure();
    if (!input_bytes || !output_bytes || !input_offset || !output_offset)
      admitted_fault();
    plans[index] = {total_rows, input_offset.value(), output_offset.value(),
                    input_bytes.value(), output_bytes.value()};
    total_rows = next_rows.value();
  }

  DeviceBinding batch_input;
  DeviceBinding batch_output;
  try {
    const auto input_bytes = checked_multiply(
        checked_multiply(total_rows, first->logical_k,
                         "Q4.2 deferred batch input extent overflows"),
        first->activation.input_element_bytes,
        "Q4.2 deferred batch input extent overflows");
    const auto output_bytes = checked_multiply(
        checked_multiply(total_rows, first->logical_n,
                         "Q4.2 deferred batch output extent overflows"),
        first->activation.output_element_bytes,
        "Q4.2 deferred batch output extent overflows");
    batch_input = bind_device(packed_input, input_bytes, first->runtime,
                              activation_dtype(first->activation.input),
                              "Q4.2 deferred batch input is invalid");
    batch_output = bind_device(
        packed_output,
        fused_silu_batch ? std::max(input_bytes, output_bytes) : output_bytes,
        first->runtime, activation_dtype(first->activation.output),
        "Q4.2 deferred batch output is invalid");
    if (!(batch_input.buffer.usage() & vk::BufferUsageFlagBits::eTransferDst) ||
        !(batch_output.buffer.usage() &
          vk::BufferUsageFlagBits::eTransferSrc) ||
        (fused_silu_batch && !(batch_output.buffer.usage() &
                               vk::BufferUsageFlagBits::eTransferDst)))
      admitted_fault();
  } catch (...) {
    admitted_fault();
  }

  std::array<PhysicalAccessRange, 32 * (kMaximumDescriptorCount + 2) + 2>
      accesses{};
  std::size_t access_count = 0;
  const auto append_access = [&](std::uint64_t identity, std::size_t offset,
                                 std::size_t bytes, bool write) {
    if (!identity || !bytes || access_count == accesses.size())
      return false;
    accesses[access_count++] = {PhysicalAccessDomain::VulkanBuffer, identity,
                                offset, bytes, write};
    return true;
  };
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *prepared = members[index];
    const auto &member = *prepared->impl_;
    for (std::size_t descriptor = 0;
         descriptor < member.observation.descriptors; ++descriptor) {
      // A descriptor window is coverage, not an actual read/write grant.
      // Preserve exact prototype IO when disjoint ranges share one backing.
      const auto *actual =
          descriptor == member.output_descriptor ? &member.logical_output
          : descriptor == member.input_descriptor ||
                  (member.vector_input_descriptor &&
                   descriptor == *member.vector_input_descriptor)
              ? &member.compute_input
              : nullptr;
      if (!append_access(
              actual ? actual->storage_identity
                     : member.descriptor_storage_identities[descriptor],
              actual ? actual->offset : member.descriptor_offsets[descriptor],
              actual ? actual->bytes : member.descriptor_bytes[descriptor],
              descriptor == member.output_descriptor))
        admitted_fault();
    }
    if (!fused_silu_batch && member.q8_original_input.buffer.is_valid() &&
        !append_access(member.q8_original_input.storage_identity,
                       member.q8_original_input.offset,
                       member.q8_original_input.bytes, false))
      admitted_fault();
    if (fused_silu_batch &&
        (!append_access(member.silu_gate.storage_identity,
                        member.silu_gate.offset, plans[index].input_bytes,
                        false) ||
         !append_access(member.silu_up.storage_identity, member.silu_up.offset,
                        plans[index].input_bytes, false)))
      admitted_fault();
  }
  if (!append_access(batch_input.storage_identity, batch_input.offset,
                     batch_input.bytes, true) ||
      !append_access(batch_output.storage_identity, batch_output.offset,
                     batch_output.bytes, true))
    admitted_fault();
  for (std::size_t left = 0; left < access_count; ++left)
    for (std::size_t right = left + 1; right < access_count; ++right)
      if (conflicts(accesses[left], accesses[right]))
        admitted_fault();

  if (!first->batch_table || total_rows > first->batch_table->key.maximum_rows)
    admitted_fault();
  const auto &variant = first->batch_table->variants[total_rows];
  const auto &tuned_activation = first->batch_table->activations[total_rows];
  const auto &geometry = first->batch_table->geometries[total_rows];
  const auto &pipeline = first->batch_table->pipelines[total_rows];
  const auto &conversion_pipeline =
      first->batch_table->conversion_pipelines[total_rows];
  const auto selected_accumulator = variant.identity().accumulator_storage;
  const bool selected_converted =
      is_converted_input_accumulator(selected_accumulator);
  if (fused_silu_batch &&
      selected_accumulator !=
          QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32)
    admitted_fault();
  const QuantizedVulkanOperationSelection batch_operation{
      first->logical_k,
      first->logical_n,
      first->n_begin,
      first->n_end,
      quantized_vulkan_descriptor_offset_alignment(
          first->resident_weight.destination_offset(0)),
      quantized_vulkan_descriptor_offset_alignment(
          first->source.payload_count() > 1
              ? first->resident_weight.destination_offset(1)
              : std::size_t{0}),
      quantized_vulkan_descriptor_offset_alignment(batch_input.offset),
      quantized_vulkan_descriptor_offset_alignment(
          first->has_bias ? first->logical_bias.offset : std::size_t{0}),
      quantized_vulkan_descriptor_offset_alignment(batch_output.offset),
      first->has_bias};
  if (!variant || !pipeline || geometry.group_count_x == 0 ||
      geometry.group_count_y == 0 || geometry.group_count_z == 0 ||
      (selected_converted &&
       (!first->q8_conversion_dispatch || !conversion_pipeline ||
        !first->q8_scratch.buffer.is_valid())) ||
      !variant.authenticates_source(first->source) ||
      !variant.authenticates_operation(batch_operation))
    admitted_fault();

  std::array<vk::DeviceAddress, 5> fixed_addresses{};
  try {
    {
      if (!first->fixed_projection_push || !first->invocation_arguments)
        admitted_fault();
      const auto address = [&](const DeviceBinding &binding,
                               std::size_t) {
        return binding.buffer.device_address() + binding.offset;
      };
      fixed_addresses[0] = address(
          selected_converted ? first->q8_scratch : batch_input,
          selected_converted ? sizeof(std::uint32_t)
                             : tuned_activation.input_element_bytes);
      fixed_addresses[1] = address(batch_output,
                                   tuned_activation.output_element_bytes);
      if (fused_silu_batch) {
        fixed_addresses[2] = address(batch_input, sizeof(float));
        fixed_addresses[3] = address(batch_output, sizeof(float));
        fixed_addresses[4] = address(batch_input, sizeof(float));
      } else if (selected_converted) {
        fixed_addresses[2] = address(batch_input,
                                     tuned_activation.input_element_bytes);
      }
    }
  } catch (...) {
    admitted_fault();
  }

  // No operation is changed before this point.  From here onward every
  // operation is already admitted, so failure is an invariant violation.
  try {
    const auto selected_kernel = selected_kernel_id(variant);
    auto correlation = first->dispatch.record().correlation;
    correlation.packed_rows = total_rows;
    auto detail = first->dispatch.record().detail;
    detail.workload.rows = total_rows;
    detail.workload.input_bytes = checked_multiply(
        checked_multiply(total_rows, first->logical_k,
                         "Q4.2 deferred diagnostic input overflows"),
        sizeof(float), "Q4.2 deferred diagnostic input bytes overflow");
    detail.workload.output_bytes = checked_multiply(
        checked_multiply(total_rows, first->logical_n,
                         "Q4.2 deferred diagnostic output overflows"),
        sizeof(float), "Q4.2 deferred diagnostic output bytes overflow");
    const auto logical_multiplications = checked_multiply(
        checked_multiply(total_rows, first->logical_k,
                         "Q4.2 deferred diagnostic multiplication extent "
                         "overflows"),
        first->logical_n,
        "Q4.2 deferred diagnostic multiplication count overflows");
    detail.workload.useful_arithmetic_operations =
        checked_multiply(logical_multiplications, std::size_t{2},
                         "Q4.2 deferred diagnostic arithmetic count overflows");
    detail.logical_multiplications = logical_multiplications;
    detail.logical_accumulation_additions = logical_multiplications;
    detail.cohort_members = members.size();
    detail.activation_input_implementation =
        static_cast<std::uint8_t>(tuned_activation.input);
    detail.activation_output_implementation =
        static_cast<std::uint8_t>(tuned_activation.output);
    detail.computation_mode =
        static_cast<std::uint8_t>(tuned_activation.computation_mode);
    detail.tuning_decision = static_cast<std::uint8_t>(
        first->batch_table->tuning_decisions[total_rows]);
    detail.tuning_candidate_count =
        first->batch_table->tuning_candidate_counts[total_rows];
    // The replacement physical command always gathers multiple logical
    // inputs, so its diagnostic inventory must retain the barrier encoded by
    // encode_command_body() rather than the first singleton's zero value.
    detail.producer_to_gather_barriers = 1;
    first->dispatch.retarget_deferred(vulkan_kernel_identity(selected_kernel),
                                      {geometry.group_count_x,
                                       geometry.group_count_y,
                                       geometry.group_count_z},
                                      correlation, detail.workload, detail);
    if (first->q8_conversion_dispatch) {
      if (selected_converted) {
        const auto layout = converted_input_scratch_layout(
            selected_accumulator, total_rows, first->logical_k);
        const auto conversion_plan = plan_converted_input(
            *first->runtime, total_rows, first->logical_k, first->logical_k,
            layout, fused_silu_batch);
        auto conversion_detail = detail;
        conversion_detail.workload.output_bytes = layout.bytes;
        conversion_detail.logical_multiplications = 0;
        conversion_detail.logical_accumulation_additions = 0;
        first->q8_conversion_dispatch.retarget_deferred(
            vulkan_kernel_identity(
                fused_silu_batch
                    ? VulkanKernelId::QuantizedInt16SiluInputConversion
                    : converted_input_kernel_id(selected_accumulator)),
            {conversion_plan.groups,
             1, 1},
            correlation, conversion_detail.workload, conversion_detail);
        first->q8_original_input = batch_input;
        first->q8_conversion_push = conversion_plan.push;
        if (first->q8_fixed_conversion_push)
          first->q8_fixed_conversion_push->conversion = conversion_plan.push;
        if (fused_silu_batch)
          first->fused_conversion_sources = {batch_input, batch_output};
        // The current frame below selects the gathered BDA inputs and scratch.
        first->observation.q8act1_converted_input = true;
        first->observation.q8act1_scratch_bytes = layout.bytes;
        first->observation.q8act1_original_input_storage_identity =
            batch_input.storage_identity;
      } else {
        first->q8_conversion_dispatch.cancel_before_submission();
      }
    }
    if (first->deferred_batch_pre_copy_timing) {
      auto copy_detail = detail;
      copy_detail.workload = {total_rows, 0, 0, detail.workload.input_bytes,
                              0,          0, 0};
      copy_detail.logical_multiplications = 0;
      copy_detail.logical_accumulation_additions = 0;
      copy_detail.copy_regions =
          members.size() * (fused_silu_batch ? std::size_t{2} : 1U);
      copy_detail.transfer_bytes =
          fused_silu_batch
              ? checked_multiply(detail.workload.input_bytes, std::size_t{2},
                                 "fused SiLU batch gather bytes overflow")
              : detail.workload.input_bytes;
      copy_detail.producer_to_gather_barriers = 0;
      copy_detail.compute_to_transfer_barriers = 0;
      copy_detail.activation_input_implementation = 255;
      copy_detail.activation_output_implementation = 255;
      copy_detail.computation_mode = 255;
      copy_detail.tuning_decision = 0;
      copy_detail.tuning_candidate_count = 0;
      copy_detail.tuning_probe = 0;
      for (std::size_t index = 0; index < members.size(); ++index) {
        const auto *member = members[index];
        const auto destination_offset =
            checked_add(batch_input.offset, plans[index].input_offset,
                        "Q4.2 diagnostic batch input offset overflows");
        const auto &source = fused_silu_batch ? member->impl_->silu_gate
                                              : member->impl_->logical_input;
        copy_detail.transfer_range_fingerprint =
            vulkan_transfer_range_fingerprint(
                copy_detail.transfer_range_fingerprint, source.storage_identity,
                source.offset, batch_input.storage_identity, destination_offset,
                plans[index].input_bytes);
        if (fused_silu_batch) {
          const auto up_destination =
              checked_add(batch_output.offset, plans[index].input_offset,
                          "fused SiLU diagnostic up offset overflows");
          copy_detail.transfer_range_fingerprint =
              vulkan_transfer_range_fingerprint(
                  copy_detail.transfer_range_fingerprint,
                  member->impl_->silu_up.storage_identity,
                  member->impl_->silu_up.offset, batch_output.storage_identity,
                  up_destination, plans[index].input_bytes);
        }
      }
      copy_detail.first_source_storage_identity =
          fused_silu_batch
              ? members.front()->impl_->silu_gate.storage_identity
              : members.front()->impl_->logical_input.storage_identity;
      copy_detail.first_source_offset_bytes =
          fused_silu_batch ? members.front()->impl_->silu_gate.offset
                           : members.front()->impl_->logical_input.offset;
      copy_detail.first_destination_storage_identity =
          batch_input.storage_identity;
      copy_detail.first_destination_offset_bytes = batch_input.offset;
      first->deferred_batch_pre_copy_timing.retarget_deferred(
          {VulkanDeviceOperationKind::DeviceToDeviceCopy,
           vulkan_packed_member_copy_operation_id(
               static_cast<std::uint32_t>(selected_kernel), false),
           1},
          copy_detail);
      first->pre_copy_timing = std::move(first->deferred_batch_pre_copy_timing);
    }
    if (first->deferred_batch_post_copy_timing) {
      auto copy_detail = detail;
      copy_detail.workload = {
          total_rows, 0, 0, 0, 0, detail.workload.output_bytes, 0};
      copy_detail.logical_multiplications = 0;
      copy_detail.logical_accumulation_additions = 0;
      copy_detail.copy_regions = members.size();
      copy_detail.transfer_bytes = detail.workload.output_bytes;
      copy_detail.producer_to_gather_barriers = 0;
      copy_detail.producer_to_compute_barriers = 0;
      copy_detail.compute_to_transfer_barriers = 0;
      copy_detail.activation_input_implementation = 255;
      copy_detail.activation_output_implementation = 255;
      copy_detail.computation_mode = 255;
      copy_detail.tuning_decision = 0;
      copy_detail.tuning_candidate_count = 0;
      copy_detail.tuning_probe = 0;
      for (std::size_t index = 0; index < members.size(); ++index) {
        const auto *member = members[index];
        const auto source_offset =
            checked_add(batch_output.offset, plans[index].output_offset,
                        "Q4.2 diagnostic batch output offset overflows");
        copy_detail.transfer_range_fingerprint =
            vulkan_transfer_range_fingerprint(
                copy_detail.transfer_range_fingerprint,
                batch_output.storage_identity, source_offset,
                member->impl_->logical_output.storage_identity,
                member->impl_->logical_output.offset,
                plans[index].output_bytes);
      }
      copy_detail.first_source_storage_identity = batch_output.storage_identity;
      copy_detail.first_source_offset_bytes = batch_output.offset;
      copy_detail.first_destination_storage_identity =
          members.front()->impl_->logical_output.storage_identity;
      copy_detail.first_destination_offset_bytes =
          members.front()->impl_->logical_output.offset;
      first->deferred_batch_post_copy_timing.retarget_deferred(
          {VulkanDeviceOperationKind::DeviceToDeviceCopy,
           vulkan_packed_member_copy_operation_id(
               static_cast<std::uint32_t>(selected_kernel), true),
           1},
          copy_detail);
      first->post_copy_timing =
          std::move(first->deferred_batch_post_copy_timing);
    }

    first->variant = variant;
    first->activation = tuned_activation;
    first->pipeline = pipeline;
    if (selected_converted && !fused_silu_batch)
      first->q8_conversion_pipeline = conversion_pipeline;
    first->q8_selected = selected_converted;
    first->push.m = checked_u32(total_rows, "Q4.2 batch rows overflow");
    first->push.input_row_stride_elements = checked_u32(
        selected_converted ? first->q8_conversion_push[3] : first->logical_k,
        "Q4.2 batch input stride overflow");
    first->push.output_row_stride_elements =
        checked_u32(first->logical_n, "Q4.2 batch output stride overflow");
    first->fixed_projection_push->gemm = first->push;
    const auto &gemm_input =
        selected_converted ? first->q8_scratch : batch_input;
    first->compute_input = gemm_input;
    first->retained_storage[first->input_descriptor] = gemm_input.storage;
    if (first->vector_input_descriptor)
      first->retained_storage[*first->vector_input_descriptor] =
          gemm_input.storage;
    first->retained_storage[first->output_descriptor] = batch_output.storage;
    first->retained_buffers[first->input_descriptor] = gemm_input.buffer;
    if (first->vector_input_descriptor)
      first->retained_buffers[*first->vector_input_descriptor] =
          gemm_input.buffer;
    first->retained_buffers[first->output_descriptor] = batch_output.buffer;
    first->descriptor_storage_identities[first->input_descriptor] =
        gemm_input.storage_identity;
    if (first->vector_input_descriptor)
      first->descriptor_storage_identities[*first->vector_input_descriptor] =
          gemm_input.storage_identity;
    first->descriptor_storage_identities[first->output_descriptor] =
        batch_output.storage_identity;
    first->descriptor_offsets[first->input_descriptor] = gemm_input.offset;
    first->descriptor_bytes[first->input_descriptor] = gemm_input.bytes;
    if (first->vector_input_descriptor) {
      first->descriptor_offsets[*first->vector_input_descriptor] =
          gemm_input.offset;
      first->descriptor_bytes[*first->vector_input_descriptor] =
          gemm_input.bytes;
    }
    first->descriptor_offsets[first->output_descriptor] = batch_output.offset;
    first->descriptor_bytes[first->output_descriptor] = batch_output.bytes;

    // Publish the gathered BDA inputs without changing model pointers in the
    // same caller-owned frame. Physical readers remain retained above.
    {
      const auto current = std::span(fixed_addresses).first(
          fused_silu_batch ? 5 : selected_converted ? 3 : 2);
      std::memcpy(first->invocation_arguments->buffer.persistent_mapped_data() +
                      first->invocation_arguments->offset_bytes,
                  current.data(), current.size_bytes());
    }

    first->observation.kernel = selected_kernel;
    first->observation.variant = variant.identity();
    first->observation.geometry = geometry;
    first->observation.input_storage_identity = gemm_input.storage_identity;
    first->observation.output_storage_identity = batch_output.storage_identity;
    first->observation.deferred_batch_timestamp_query_pairs = 0;
    first->deferred_batch_role = QuantizedVulkanDeferredBatchRole::None;
    first->deferred_batch_compatibility_identity = {};
    first->combined_member_count = members.size();
    for (std::size_t index = 0; index < members.size(); ++index) {
      auto *member = members[index]->impl_.get();
      member->combined_row_begin = plans[index].row_begin;
      member->combined_input_offset =
          checked_add(batch_input.offset, plans[index].input_offset,
                      "Q4.2 batch input offset overflows");
      member->combined_output_offset =
          checked_add(batch_output.offset, plans[index].output_offset,
                      "Q4.2 batch output offset overflows");
      member->combined_input_bytes = plans[index].input_bytes;
      member->combined_output_bytes = plans[index].output_bytes;
      if (index != 0) {
        member->dispatch.cancel_before_submission();
        if (member->q8_conversion_dispatch)
          member->q8_conversion_dispatch.cancel_before_submission();
        if (member->deferred_batch_pre_copy_timing)
          member->deferred_batch_pre_copy_timing.cancel_before_submission();
        if (member->deferred_batch_post_copy_timing)
          member->deferred_batch_post_copy_timing.cancel_before_submission();
        member->deferred_batch_role = QuantizedVulkanDeferredBatchRole::None;
        member->deferred_batch_compatibility_identity = {};
        member->observation.deferred_batch_timestamp_query_pairs = 0;
      }
    }
    auto root = std::move(members.front()->impl_);
    auto *tail = root.get();
    for (std::size_t index = 1; index < members.size(); ++index) {
      tail->combined_next = std::move(members[index]->impl_);
      tail = tail->combined_next.get();
    }
    physical.impl_ = std::move(root);
  } catch (...) {
    admitted_fault();
  }
}

void PreparedQuantizedVulkanGemm::cancel_before_submission() noexcept {
  if (!impl_ || (impl_->state != Impl::State::Prepared &&
                 impl_->state != Impl::State::Suspended))
    admitted_fault();
  impl_->for_each_row_tile([](Impl &tile) {
    for (auto &transfer : tile.transfers)
      if (transfer)
        transfer.request_cancel();
  });
  impl_->cancel_device_records_before_submission();
  impl_->settle_combined(QuantizedVulkanGemmOutcome::Cancelled);
  release_settled_resources();
}

void PreparedQuantizedVulkanGemm::submit() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  auto &value = *impl_;
  const auto cancelled = [&] { return value.combined_cancelled(); };
  if (cancelled()) {
    value.cancel_device_records_before_submission();
    value.settle_combined(QuantizedVulkanGemmOutcome::Cancelled);
    return;
  }
  bool uploads_cancelled = false;
  value.for_each_row_tile([&](Impl &tile) {
    if (!uploads_cancelled && !tile.composed_host_transfers &&
        tile.execute_pre_uploads() == PreparedVulkanTransferOutcome::Cancelled)
      uploads_cancelled = true;
  });
  if (uploads_cancelled || cancelled()) {
    value.cancel_device_records_before_submission();
    value.settle_combined(QuantizedVulkanGemmOutcome::Cancelled);
    return;
  }
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanQueueSubmission);
    value.ensure_command();
    const auto command = value.command.submission_handle();
    value.command.mark_submitted();
    const vk::SubmitInfo submit_info(0, nullptr, nullptr, 1, &command);
    {
      std::lock_guard lock(value.runtime->queue_mutex());
      value.runtime->reset_fence_for_submission(value.fence);
      value.queue_submission =
          value.runtime->prepare_queue_submission_locked(*value.fence);
      value.runtime->submit_compute_queue(submit_info, *value.fence);
      value.runtime->finish_queue_submission_locked(value.queue_submission);
    }
    value.for_each_row_tile([&](Impl &tile) {
      tile.queue_submission = value.queue_submission;
      if (tile.composed_host_transfers)
        tile.mark_staged_host_commands_submitted();
    });
    value.mark_tile_records_submitted(value.queue_submission);
  } catch (...) {
    admitted_fault();
  }
}

QuantizedVulkanGemmOutcome PreparedQuantizedVulkanGemm::complete() noexcept {
  if (!impl_ || (impl_->state != Impl::State::Submitted &&
                 impl_->state != Impl::State::Settled))
    admitted_fault();
  auto &value = *impl_;
  if (value.state == Impl::State::Settled) {
    const auto outcome = value.settled_outcome;
    release_settled_resources();
    return outcome;
  }
  const auto cancelled = [&] { return value.combined_cancelled(); };
  VulkanQueueCompletionAuthority completion;
  try {
    const auto operations = value.covered_operation_count();
    if (value.composed_host_transfers) {
      completion = value.runtime->wait_for_queue_submission(
          value.queue_submission, ExecutionDiagnosticFenceRole::QuantizedGemm,
          operations, std::max<std::size_t>(1, value.logical_rows));
    } else if (wait_for_vulkan_fence(
                   value.runtime->device(), *value.fence,
                   value.runtime->runtime_identity(),
                   ExecutionDiagnosticFenceRole::QuantizedGemm, operations,
                   std::max<std::size_t>(1, value.logical_rows)) !=
               vk::Result::eSuccess)
      admitted_fault();
    value.for_each_row_tile(
        [](const Impl &tile) { tile.capture_int8_input_for_test(); });
  } catch (...) {
    admitted_fault();
  }
  value.command.mark_settled();
  value.consume_tile_records_after_completion();
  const bool publish = !cancelled() && value.claim_combined_publication();
  value.for_each_row_tile([&](Impl &tile) {
    if (tile.composed_host_transfers)
      tile.complete_staged_host_transfers(completion, publish);
  });
  if (!publish) {
    value.settle_combined(QuantizedVulkanGemmOutcome::Cancelled);
    release_settled_resources();
    return QuantizedVulkanGemmOutcome::Cancelled;
  }
  value.for_each_row_tile([](Impl &tile) {
    if (tile.output_transfer && !tile.composed_host_transfers) {
      auto &transfer = tile.transfers[tile.pre_transfer_count];
      const auto outcome = transfer.execute();
      if (outcome == PreparedVulkanTransferOutcome::Success)
        transfer.take_completion().acknowledge();
      if (outcome != PreparedVulkanTransferOutcome::Success)
        admitted_fault();
    }
  });
  value.settle_combined(QuantizedVulkanGemmOutcome::Published);
  release_settled_resources();
  return QuantizedVulkanGemmOutcome::Published;
}

QuantizedVulkanGemmOutcome PreparedQuantizedVulkanGemm::execute() noexcept {
  submit();
  return complete();
}

void PreparedQuantizedVulkanGemm::separate_host_bridge_transfers(
    std::vector<PreparedVulkanTransfer> &uploads,
    std::vector<PreparedVulkanTransfer> &downloads) {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  std::size_t upload_count = 0;
  std::size_t download_count = 0;
  impl_->for_each_row_tile([&](const Impl &tile) {
    upload_count += tile.pre_transfer_count;
    download_count += tile.output_transfer;
  });
  uploads.reserve(uploads.size() + upload_count);
  downloads.reserve(downloads.size() + download_count);
  impl_->for_each_row_tile([&](Impl &tile) {
    for (std::size_t index = 0; index < tile.pre_transfer_count; ++index)
      uploads.push_back(std::move(tile.transfers[index]));
    if (tile.output_transfer)
      downloads.push_back(
          std::move(tile.transfers[tile.pre_transfer_count]));
    tile.pre_transfer_count = 0;
    tile.output_transfer = false;
    tile.composed_host_transfers = false;
  });
}

bool PreparedQuantizedVulkanGemm::host_bridge_transfers_use_staging()
    const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    return false;
  bool supported = true;
  impl_->for_each_row_tile([&](const Impl &tile) {
    supported &= ((!tile.pre_transfer_count && !tile.output_transfer) ||
                  tile.composed_host_transfers);
  });
  return supported;
}

bool PreparedQuantizedVulkanGemm::ready_for_composed_batch(
    const std::shared_ptr<VulkanRuntime> &runtime) const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared ||
      impl_->runtime != runtime || impl_->combined_cancelled())
    return false;
  bool ready = true;
  impl_->for_each_row_tile([&](const Impl &tile) {
    ready &= tile.state == Impl::State::Prepared &&
             tile.pre_transfer_count == 0 && !tile.output_transfer;
  });
  return ready;
}

std::shared_ptr<VulkanRuntime>
PreparedQuantizedVulkanGemm::runtime_for_composed_batch() const noexcept {
  return impl_ ? impl_->runtime : nullptr;
}

vk::CommandBuffer
PreparedQuantizedVulkanGemm::command_for_composed_batch() const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  impl_->ensure_command();
  return impl_->command.submission_handle();
}

void PreparedQuantizedVulkanGemm::replay_into_composed_command(
    vk::CommandBuffer command) noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared || !command)
    admitted_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    // The composed-command owner holds the lane; never acquire another host
    // access guard while appending this member to that destination.
    impl_->for_each_row_tile([&](Impl &tile) {
      // Deferred complete-M preparation may reserve a conversion record for a
      // wider candidate even when the finally selected physical variant reads
      // Float32 directly.  No command body will encode that record; retire it
      // before the covering submission so settlement visits exactly the
      // records represented by this physical command.
      if (!tile.q8_selected && tile.q8_conversion_dispatch)
        tile.q8_conversion_dispatch.cancel_before_submission();
      tile.encode_command_body(command, tile.dispatch.has_encoding(), false,
                               true);
    });
  } catch (...) {
    admitted_fault();
  }
}

void PreparedQuantizedVulkanGemm::record_into_retained_composed_command(
    vk::CommandBuffer command) noexcept {
  if (!retained_composed_command_compatible() || !command)
    admitted_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    impl_->for_each_row_tile([&](Impl &tile) {
      if (!tile.q8_selected && tile.q8_conversion_dispatch)
        tile.q8_conversion_dispatch.cancel_before_submission();
      if (tile.probe_interval)
        admitted_fault();
      tile.encode_command_body(command, false, true, true);
    });
  } catch (...) {
    admitted_fault();
  }
}

std::size_t PreparedQuantizedVulkanGemm::retained_compute_command_count()
    const noexcept {
  std::size_t count = 0;
  if (impl_)
    impl_->for_each_row_tile([&](const Impl &tile) {
      count += 1 + (tile.q8_selected && bool(tile.q8_conversion_dispatch));
    });
  return count;
}

void PreparedQuantizedVulkanGemm::record_retained_compute_command(
    std::size_t index, vk::CommandBuffer command) noexcept {
  if (!retained_composed_command_compatible() || !command ||
      index >= retained_compute_command_count())
    admitted_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    Impl *selected = nullptr;
    bool conversion = false;
    // O(physical tiles), bounded by the existing row-tile partition. Keep the
    // conversion immediately before its own GEMM in the flat command list.
    impl_->for_each_row_tile([&](Impl &tile) {
      if (selected)
        return;
      const bool converts = tile.q8_selected && tile.q8_conversion_dispatch;
      const auto count = std::size_t{1} + converts;
      if (index >= count) {
        index -= count;
        return;
      }
      selected = &tile;
      conversion = converts && index == 0;
    });
    if (!selected)
      admitted_fault();
    auto &tile = *selected;
    if (!tile.q8_selected && tile.q8_conversion_dispatch)
      tile.q8_conversion_dispatch.cancel_before_submission();
    if (conversion) {
      tile.bind_input_conversion(command);
      tile.q8_conversion_dispatch.encode_retained_secondary(command);
    } else {
      tile.bind_projection(command);
      tile.dispatch.encode_retained_secondary(command);
    }
  } catch (...) {
    admitted_fault();
  }
}

void PreparedQuantizedVulkanGemm::record_retained_compute_calls(
    vk::CommandBuffer primary,
    std::span<const vk::CommandBuffer> secondaries) noexcept {
  if (!retained_composed_command_compatible() || !primary ||
      secondaries.size() != retained_compute_command_count())
    admitted_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    std::size_t index = 0;
    impl_->for_each_row_tile([&](Impl &tile) {
      if (tile.test_control && tile.test_control->during_command_pool_access)
        tile.test_control->during_command_pool_access(tile.test_control->context);
      tile.encode_inputs(primary, false, true);
      if (tile.q8_selected && tile.q8_conversion_dispatch) {
        if (tile.serial_converted_input)
          tile.synchronize_converted_input(primary);
        tile.q8_conversion_dispatch.execute_retained_secondary(
            primary, secondaries[index++]);
        tile.synchronize_converted_input(primary);
      }
      tile.dispatch.execute_retained_secondary(primary, secondaries[index++]);
      tile.encode_outputs(primary, false, true, true);
    });
  } catch (...) {
    admitted_fault();
  }
}

void PreparedQuantizedVulkanGemm::adopt_retained_composed_command(
    bool compute_only) noexcept {
  if (!retained_composed_command_compatible())
    admitted_fault();
  impl_->for_each_row_tile([&](Impl &tile) {
    if (!tile.q8_selected && tile.q8_conversion_dispatch)
      tile.q8_conversion_dispatch.cancel_before_submission();
    if (tile.probe_interval)
      admitted_fault();
    if (!compute_only && tile.pre_copy_timing)
      tile.pre_copy_timing.adopt_retained_encoding();
    if (tile.q8_conversion_dispatch)
      tile.q8_conversion_dispatch.adopt_retained_encoding();
    tile.dispatch.adopt_retained_encoding();
    if (!compute_only && tile.post_copy_timing)
      tile.post_copy_timing.adopt_retained_encoding();
  });
}

bool PreparedQuantizedVulkanGemm::retained_composed_command_compatible()
    const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    return false;
  bool compatible = true;
  impl_->for_each_row_tile([&](const Impl &tile) {
    // A decode-program generation fixes the combined member chain and all
    // gather/scatter ranges. Only tuning probes retain physical timestamp
    // queries whose reset/write commands cannot be reused across turns.
    compatible = compatible && !tile.probe_interval;
  });
  return compatible;
}

bool PreparedQuantizedVulkanGemm::retained_composed_command_matches()
    const noexcept {
  // Current pointers are frame values; no mutable descriptor binding exists.
  return retained_composed_command_compatible();
}

std::optional<QuantizedVulkanRetainedCommandBinding>
PreparedQuantizedVulkanGemm::capture_retained_command_binding(
    bool compute_only) const {
  if (!retained_composed_command_compatible())
    return std::nullopt;
  QuantizedVulkanRetainedCommandBinding binding;
  bool supported = true;
  impl_->for_each_row_tile([&](const Impl &tile) {
    // The ordered producer may already have converted this activation into
    // the shared scratch bank. Its consumer has no conversion dispatch; the
    // retained binding must record that omission and the exact scratch view.
    const bool conversion_required =
        tile.q8_selected &&
        !tile.observation.q8act1_reused_converted_input;
    // Independent transfers retain separate host authority. Device copies
    // are replayable only with their complete ordered physical bindings.
    if (!tile.fixed_projection_push || !tile.pipeline ||
        tile.combined_member_count != 1 || tile.composed_host_transfers ||
        (tile.q8_selected &&
         conversion_required != bool(tile.q8_conversion_dispatch)) ||
        (tile.observation.q8act1_reused_converted_input && !tile.q8_selected) ||
        (conversion_required &&
         (!tile.q8_conversion_pipeline || !tile.q8_fixed_conversion_push)) ||
        tile.pre_transfer_count || tile.output_transfer) {
      supported = false;
      return;
    }
    const auto &record = tile.dispatch.record();
    const auto push = std::as_bytes(std::span(&*tile.fixed_projection_push, 1))
                          .first(tile.fixed_projection_push_bytes);
    QuantizedVulkanRetainedCommandBinding::Tile saved{
        tile.pipeline->pipeline(), record.kernel.id(),
        record.kernel.revision(), record.workgroups,
        {push.begin(), push.end()}, std::nullopt,
        tile.observation.q8act1_reused_converted_input,
        tile.evaluation_owned_fence};
    saved.device_active_push = tile.device_active_row_push;
    saved.palette_push = tile.palette_push;
    if (!compute_only) {
      saved.argument_dependency = tile.recorded_argument_dependency();
      saved.input_dependency = tile.recorded_input_dependency();
      saved.count_dependency = tile.recorded_count_dependency();
      saved.primary_invocation_frame = tile.primary_invocation_frame;
      saved.pre_copies.reserve(tile.pre_copies.size());
      saved.post_copies.reserve(tile.post_copies.size());
      for (const auto &copy : tile.pre_copies)
        saved.pre_copies.emplace_back(copy);
      for (const auto &copy : tile.post_copies)
        saved.post_copies.emplace_back(copy);
    }
    if (conversion_required) {
      const auto &conversion_record = tile.q8_conversion_dispatch.record();
      saved.conversion.emplace(
          QuantizedVulkanRetainedCommandBinding::Conversion{
              tile.q8_conversion_pipeline->pipeline(),
              conversion_record.kernel.id(),
              conversion_record.kernel.revision(),
              conversion_record.workgroups,
              tile.q8_conversion_push,
              tile.q8_original_input.buffer.buffer(),
              tile.q8_original_input.offset, tile.q8_original_input.bytes,
              tile.q8_scratch.buffer.buffer(), tile.q8_scratch.offset,
              tile.q8_scratch.bytes});
      if (!compute_only)
        saved.conversion->fused_sources = tile.recorded_fused_sources();
      saved.conversion->global_compute_dependency =
          tile.fixed_current_operand_command();
      saved.conversion->serial_reuse = tile.serial_converted_input;
      if (!compute_only) {
        const auto dependency = tile.recorded_conversion_dependency();
        saved.conversion->scratch = dependency.buffer;
        saved.conversion->scratch_offset = dependency.offset;
        saved.conversion->scratch_bytes = dependency.range;
      }
      if (tile.q8_fixed_conversion_push)
        saved.conversion->fixed_argument_address =
            tile.q8_fixed_conversion_push->argument_address;
    }
    binding.tiles.push_back(std::move(saved));
  });
  if (!supported || binding.tiles.empty())
    return std::nullopt;
  return binding;
}

bool QuantizedVulkanRetainedCommandBinding::same_compute_key(
    const QuantizedVulkanRetainedCommandBinding &other) const noexcept {
  if (tiles.size() != other.tiles.size())
    return false;
  for (std::size_t i = 0; i < tiles.size(); ++i) {
    const auto &left = tiles[i];
    const auto &right = other.tiles[i];
    if (left.dispatch_key() != right.dispatch_key() ||
        left.conversion.has_value() != right.conversion.has_value() ||
        (left.conversion &&
         left.conversion->compute_key() != right.conversion->compute_key()))
      return false;
  }
  return true;
}

bool PreparedQuantizedVulkanGemm::matches_retained_command_binding(
    const QuantizedVulkanRetainedCommandBinding &binding,
    bool compute_only) const noexcept {
  if (!retained_composed_command_matches() || binding.tiles.empty())
    return false;
  std::size_t index = 0;
  bool matches = true;
  impl_->for_each_row_tile([&](const Impl &tile) {
    if (index >= binding.tiles.size()) {
      matches = false;
      return;
    }
    const auto &saved = binding.tiles[index++];
    const bool conversion_required =
        tile.q8_selected &&
        !tile.observation.q8act1_reused_converted_input;
    if (!tile.fixed_projection_push || !tile.pipeline ||
        tile.combined_member_count != 1 || tile.composed_host_transfers ||
        // A deferred complete-M candidate can keep an unused conversion
        // record after the selected variant switches to direct activation
        // input.
        // The retained adopter cancels that record before submission; only a
        // selected Q8 variant needs its conversion command to match.
        (tile.q8_selected &&
         conversion_required != bool(tile.q8_conversion_dispatch)) ||
        tile.observation.q8act1_reused_converted_input !=
            saved.reused_converted_input ||
        (tile.q8_selected &&
         conversion_required != saved.conversion.has_value()) ||
        (conversion_required &&
         (!tile.q8_conversion_pipeline || !tile.q8_fixed_conversion_push)) ||
        tile.pre_transfer_count || tile.output_transfer ||
        (!compute_only &&
         (tile.pre_copies.size() != saved.pre_copies.size() ||
          tile.post_copies.size() != saved.post_copies.size()))) {
      matches = false;
      return;
    }
    if ((!compute_only &&
         (tile.primary_invocation_frame != saved.primary_invocation_frame ||
          tile.recorded_argument_dependency() != saved.argument_dependency ||
          tile.recorded_input_dependency() != saved.input_dependency ||
          tile.recorded_count_dependency() != saved.count_dependency)) ||
        tile.device_active_row_push != saved.device_active_push ||
        tile.palette_push != saved.palette_push) {
      matches = false;
      return;
    }
    const auto &record = tile.dispatch.record();
    const auto push = std::as_bytes(std::span(&*tile.fixed_projection_push, 1))
                          .first(tile.fixed_projection_push_bytes);
    if (tile.pipeline->pipeline() != saved.pipeline ||
        record.kernel.id() != saved.kernel ||
        record.kernel.revision() != saved.kernel_revision ||
        record.workgroups.x != saved.workgroups.x ||
        record.workgroups.y != saved.workgroups.y ||
        record.workgroups.z != saved.workgroups.z ||
        (!compute_only &&
         tile.evaluation_owned_fence != saved.evaluation_owned_fence) ||
        !std::equal(push.begin(), push.end(), saved.push_constants.begin(),
                    saved.push_constants.end())) {
      matches = false;
      return;
    }
    for (std::size_t i = 0; !compute_only && i < saved.pre_copies.size(); ++i)
      if (!saved.pre_copies[i].matches(tile.pre_copies[i]))
        matches = false;
    for (std::size_t i = 0; !compute_only && i < saved.post_copies.size(); ++i)
      if (!saved.post_copies[i].matches(tile.post_copies[i]))
        matches = false;
    if (saved.conversion) {
      const auto &conversion = *saved.conversion;
      if ((!compute_only &&
           tile.recorded_fused_sources() != conversion.fused_sources) ||
          tile.fixed_current_operand_command() !=
              conversion.global_compute_dependency ||
          (!compute_only &&
           tile.serial_converted_input != conversion.serial_reuse)) {
        matches = false;
        return;
      }
      const auto &conversion_record = tile.q8_conversion_dispatch.record();
      if (tile.q8_conversion_pipeline->pipeline() != conversion.pipeline ||
          conversion_record.kernel.id() != conversion.kernel ||
          conversion_record.kernel.revision() != conversion.kernel_revision ||
          conversion_record.workgroups.x != conversion.workgroups.x ||
          conversion_record.workgroups.y != conversion.workgroups.y ||
          conversion_record.workgroups.z != conversion.workgroups.z ||
          tile.q8_conversion_push != conversion.push_constants ||
          (tile.q8_fixed_conversion_push
               ? std::optional<vk::DeviceAddress>(
                     tile.q8_fixed_conversion_push->argument_address)
               : std::nullopt) != conversion.fixed_argument_address ||
          // Invocation-bank commands read current source and scratch offsets
          // inside the recorded descriptor/barrier windows; native commands
          // still pin both exact ranges.
          (!compute_only &&
           (!tile.invocation_arguments || tile.q8_fixed_conversion_push) &&
           !tile.fixed_current_operand_command() &&
           (tile.q8_original_input.buffer.buffer() !=
                conversion.original_input ||
            (!tile.q8_fixed_conversion_push &&
             (tile.q8_original_input.offset != conversion.original_offset ||
              tile.q8_original_input.bytes != conversion.original_bytes)))) ||
          (!compute_only &&
           tile.recorded_conversion_dependency() !=
               vk::DescriptorBufferInfo(conversion.scratch,
                                        conversion.scratch_offset,
                                        conversion.scratch_bytes))) {
        matches = false;
      }
    }
  });
  return matches && index == binding.tiles.size();
}

vk::Fence
PreparedQuantizedVulkanGemm::fence_for_composed_batch() const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  return *impl_->fence;
}

void PreparedQuantizedVulkanGemm::reset_fence_for_composed_batch() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  try {
    impl_->runtime->reset_fence_for_submission(impl_->fence);
  } catch (...) {
    admitted_fault();
  }
}

void PreparedQuantizedVulkanGemm::mark_composed_batch_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  impl_->mark_tile_records_submitted(submission);
}

void PreparedQuantizedVulkanGemm::mark_secondary_composed_batch_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  impl_->mark_tile_records_submitted(submission);
}

void PreparedQuantizedVulkanGemm::
    mark_composed_batch_command_pending() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    admitted_fault();
  impl_->command.mark_submitted();
}

bool PreparedQuantizedVulkanGemm::
    complete_composed_batch_without_wait() noexcept {
  if (!impl_ || impl_->state != Impl::State::Submitted)
    admitted_fault();
  auto &value = *impl_;
  value.consume_tile_records_after_completion();
  value.command.mark_settled();
  const auto cancelled =
      value.combined_cancelled() || !value.claim_combined_publication();
  const auto outcome = cancelled ? QuantizedVulkanGemmOutcome::Cancelled
                                 : QuantizedVulkanGemmOutcome::Published;
  value.settle_combined(outcome);
  release_settled_resources();
  return outcome == QuantizedVulkanGemmOutcome::Published;
}

bool PreparedQuantizedVulkanGemm::
    complete_secondary_composed_batch_without_wait() noexcept {
  if (!impl_ || impl_->state != Impl::State::Submitted)
    admitted_fault();
  auto &value = *impl_;
  value.consume_tile_records_after_completion();
  const auto cancelled =
      value.combined_cancelled() || !value.claim_combined_publication();
  const auto outcome = cancelled ? QuantizedVulkanGemmOutcome::Cancelled
                                 : QuantizedVulkanGemmOutcome::Published;
  value.settle_combined(outcome);
  release_settled_resources();
  return outcome == QuantizedVulkanGemmOutcome::Published;
}

bool PreparedQuantizedVulkanGemm::try_submit_batch(
    std::span<PreparedQuantizedVulkanGemm *> dispatches,
    std::vector<vk::CommandBuffer> &command_scratch) noexcept {
  if (dispatches.empty() || command_scratch.capacity() < dispatches.size())
    admitted_fault();
  auto *first = dispatches.front();
  if (!first || !first->impl_ || first->impl_->state != Impl::State::Prepared)
    admitted_fault();
  const auto runtime = first->impl_->runtime;
  command_scratch.clear();
  // Validate every member before late host input can be snapshotted by first
  // encoding. A declined batch leaves all members legal for singleton retry.
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    auto *dispatch = dispatches[index];
    if (!dispatch || !dispatch->impl_ ||
        dispatch->impl_->state != Impl::State::Prepared ||
        dispatch->impl_->runtime != runtime ||
        std::find(dispatches.begin(), dispatches.begin() + index, dispatch) !=
            dispatches.begin() + index)
      return false;
    bool transferable = true;
    dispatch->impl_->for_each_row_tile([&](const Impl &tile) {
      transferable &= tile.composed_host_transfers ||
                      (!tile.pre_transfer_count && !tile.output_transfer);
    });
    if (!transferable)
      return false;
    if (dispatch->impl_->control->cancelled() ||
        !dispatch->impl_->owner->accepting())
      return false;
  }
  // Each command owns its copies. The private timing round additionally
  // orders access to its shared ranges in the command stream itself.
  for (auto *dispatch : dispatches)
    command_scratch.push_back(dispatch->command_for_composed_batch());
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanQueueSubmission);
    for (auto *dispatch : dispatches)
      dispatch->impl_->command.mark_submitted();
    VulkanQueueSubmissionIdentity submission;
    {
      std::lock_guard lock(runtime->queue_mutex());
      runtime->reset_fence_for_submission(dispatches.back()->impl_->fence);
      submission = runtime->prepare_queue_submission_locked(
          *dispatches.back()->impl_->fence);
      runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command_scratch),
                                    *dispatches.back()->impl_->fence);
      runtime->finish_queue_submission_locked(submission);
    }
    runtime->instrumentation().batched_queue_submission_count.fetch_add(
        1, std::memory_order_relaxed);
    runtime->instrumentation().batched_command_buffer_count.fetch_add(
        command_scratch.size(), std::memory_order_relaxed);
    auto maximum =
        runtime->instrumentation().maximum_batched_command_buffer_count.load(
            std::memory_order_relaxed);
    while (maximum < command_scratch.size() &&
           !runtime->instrumentation()
                .maximum_batched_command_buffer_count.compare_exchange_weak(
                    maximum, command_scratch.size(), std::memory_order_relaxed,
                    std::memory_order_relaxed)) {
    }
    for (auto *dispatch : dispatches) {
      dispatch->impl_->queue_submission = submission;
      dispatch->impl_->for_each_row_tile([&](Impl &tile) {
        tile.queue_submission = submission;
        if (tile.composed_host_transfers)
          tile.mark_staged_host_commands_submitted();
      });
      dispatch->impl_->mark_tile_records_submitted(submission);
    }
  } catch (...) {
    admitted_fault();
  }
  return true;
}

bool PreparedQuantizedVulkanGemm::complete_batch(
    std::span<PreparedQuantizedVulkanGemm *> dispatches) noexcept {
  if (dispatches.empty())
    admitted_fault();
  auto *last = dispatches.back();
  if (!last || !last->impl_ || last->impl_->state != Impl::State::Submitted)
    admitted_fault();
  const auto runtime = last->impl_->runtime;
  for (const auto *dispatch : dispatches)
    if (!dispatch || !dispatch->impl_ ||
        dispatch->impl_->state != Impl::State::Submitted ||
        dispatch->impl_->runtime != runtime)
      admitted_fault();
  VulkanQueueCompletionAuthority completion;
  try {
    std::size_t operations = 0;
    std::size_t cohort_members = 0;
    for (const auto *dispatch : dispatches) {
      operations =
          checked_add(operations, dispatch->impl_->covered_operation_count(),
                      "Q4.2 fence operation count overflow");
      cohort_members =
          checked_add(cohort_members,
                      std::max<std::size_t>(1, dispatch->impl_->logical_rows),
                      "Q4.2 fence cohort count overflow");
    }
    completion = runtime->wait_for_queue_submission(
        last->impl_->queue_submission,
        ExecutionDiagnosticFenceRole::QuantizedGemm, operations,
        cohort_members);
  } catch (...) {
    admitted_fault();
  }
  // Check the proof against every command before releasing any retained
  // range or publishing a peer; an earlier fence cannot cover a later submit.
  for (const auto *dispatch : dispatches)
    if (!completion.covers(dispatch->impl_->queue_submission))
      admitted_fault();
  bool all_published = true;
  for (auto *dispatch : dispatches) {
    auto &value = *dispatch->impl_;
    value.command.mark_settled();
    value.consume_tile_records_after_completion();
    // One exact prefix settles all private copies. A cancelled parent drains
    // its staging without host publication while successful peers publish.
    const auto cancelled =
        value.combined_cancelled() || !value.claim_combined_publication();
    value.for_each_row_tile([&](Impl &tile) {
      if (tile.composed_host_transfers)
        tile.complete_staged_host_transfers(completion, !cancelled);
    });
    const auto outcome = cancelled ? QuantizedVulkanGemmOutcome::Cancelled
                                   : QuantizedVulkanGemmOutcome::Published;
    value.settle_combined(outcome);
    all_published &= outcome == QuantizedVulkanGemmOutcome::Published;
    dispatch->release_settled_resources();
  }
  return all_published;
}

bool PreparedQuantizedVulkanGemm::try_reuse_converted_input(
    PreparedQuantizedVulkanGemm &producer,
    PreparedQuantizedVulkanGemm &consumer) noexcept {
  auto *source = producer.impl_.get();
  auto *destination = consumer.impl_.get();
  // The reuse proof below covers one converted range. A later tile may have
  // overwritten that range by the time the next projection needs tile zero.
  if (!source || !destination || source == destination ||
      !source->row_tiles.empty() || !destination->row_tiles.empty() ||
      source->command_encoded || destination->command_encoded ||
      source->state != Impl::State::Prepared ||
      destination->state != Impl::State::Prepared ||
      source->runtime != destination->runtime || !source->q8_selected ||
      !destination->q8_selected || !source->q8_conversion_dispatch ||
      !destination->q8_conversion_dispatch ||
      source->ordered_composition_identity == 0 ||
      source->ordered_composition_identity !=
          destination->ordered_composition_identity ||
      !source->ordered_composition_scratch_slot ||
      source->ordered_composition_scratch_slot !=
          destination->ordered_composition_scratch_slot ||
      source->q8_original_input.storage_identity !=
          destination->q8_original_input.storage_identity ||
      source->q8_original_input.offset !=
          destination->q8_original_input.offset ||
      source->q8_original_input.bytes != destination->q8_original_input.bytes ||
      source->q8_scratch.storage_identity !=
          destination->q8_scratch.storage_identity ||
      source->q8_scratch.offset != destination->q8_scratch.offset ||
      source->q8_scratch.bytes != destination->q8_scratch.bytes ||
      source->q8_conversion_push != destination->q8_conversion_push)
    return false;
  destination->q8_conversion_dispatch.cancel_before_submission();
  destination->q8_conversion_dispatch = {};
  // The producer's conversion-to-GEMM dependency has already published this
  // bank. Both GEMMs only read that bank and immutable weights and write
  // disjoint outputs, so a global shader dependency between them is neither
  // required for visibility nor desirable in the retained decode graph.
  destination->observation.q8act1_reused_converted_input = true;
  return true;
}

static void validate_shared_conversion_workspace(
    const TensorHandle &scratch, std::size_t slot_bytes) {
  require((!scratch.is_valid() && slot_bytes == 0) ||
              (scratch.is_valid() && scratch.desc().dtype == TensorDType::UInt32 &&
               slot_bytes != 0 && slot_bytes % sizeof(std::uint32_t) == 0 &&
               scratch.accessible_size_bytes() >= slot_bytes),
          "Q8ACT2 shared scratch pool is invalid");
}

QuantizedVulkanGemmAuthority::QuantizedVulkanGemmAuthority(
    QuantizedVulkanGemmLimits limits,
    QuantizedVulkanGemmTuningParameters tuning,
    TensorHandle shared_converted_input_scratch,
    std::size_t shared_converted_input_scratch_slot_bytes,
    std::shared_ptr<VulkanInitializedBufferPool> initialized_transient,
    std::shared_ptr<VulkanInitializedBufferPool> initialized_tuning,
    bool serial_shared_conversion)
    : state_(std::make_shared<State>(
          limits, tuning, shared_converted_input_scratch,
          shared_converted_input_scratch_slot_bytes,
          std::move(initialized_transient), std::move(initialized_tuning),
          serial_shared_conversion)) {
  // Descriptor-free BDA projections may legitimately reserve zero descriptors.
  // Native callers still pass their actual demand through reserve().
  require(limits.operations != 0,
          "Q4.2 execution limits are incomplete");
  require(tuning.cached_shape_classes != 0 &&
              tuning.samples_per_candidate != 0 &&
              (!tuning.benchmark_batch_rows ||
               (*tuning.benchmark_batch_rows >= 1 &&
                *tuning.benchmark_batch_rows <= kInt16RegisterTileMaximumRows)) &&
              tuning.benchmark_verification_rows <= kQuantizedVulkanMaximumPhysicalRows &&
              tuning.per_shape_budget > std::chrono::nanoseconds::zero(),
          "packed GEMM tuning parameters are invalid");
  validate_shared_conversion_workspace(
      shared_converted_input_scratch, shared_converted_input_scratch_slot_bytes);
}

QuantizedVulkanGemmAuthority::~QuantizedVulkanGemmAuthority() { shutdown(); }

std::size_t quantized_vulkan_tuning_round_candidate(std::size_t candidate_count,
                                                    std::size_t round,
                                                    std::size_t position) {
  if (candidate_count == 0 || position >= candidate_count)
    throw std::invalid_argument("packed GEMM tuning round position is invalid");
  const auto shift = (round / 2) % candidate_count;
  const auto ordered_position =
      (round & 1U) == 0 ? position : candidate_count - 1 - position;
  // Rotate without making the candidate count itself an admission ceiling.
  return shift >= candidate_count - ordered_position
             ? shift - (candidate_count - ordered_position)
             : ordered_position + shift;
}

// Resolve the whole projection before the serving owner binds any scratch.
std::optional<QuantizedVulkanPrefillProjection>
QuantizedVulkanGemmAuthority::select_prefill_projection(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident, std::size_t rows,
    const QuantizedVulkanOperationSelection &operation,
    VulkanActivationKernelBinding activation,
    QuantizedVulkanConvertedInputPolicy policy, std::size_t conversion_capacity,
    bool preflight) {
  if (rows <= kQuantizedVulkanMaximumPhysicalRows ||
      activation.computation_mode != ComputationMode::Performance ||
      !allows_quantized_vulkan_quality_int16(policy))
    return std::nullopt;
  const auto family = packed_prefill_requirements(
      quantized_vulkan_kernel_physical_format(source));
  if (family.empty())
    return std::nullopt;
  require(runtime && resident, "wide prefill requires a resident projection");
  const auto request = make_quantized_vulkan_kernel_selection_request(
      source, activation.computation_mode, vulkan_activation_storage_mode(activation.input),
      vulkan_activation_storage_mode(activation.output), rows, operation);
  const auto bytes = quantized_vulkan_int16_input_scratch_layout(rows, request.k).bytes;
  const bool can_convert = bytes <= conversion_capacity;
  const auto &capability = runtime->capability_snapshot();
  const VulkanKernelRequirement *preferred = nullptr;
  for (const auto &candidate : family) {
    if ((!can_convert && is_int16_register_tile_kernel(candidate.kernel)) ||
        !vulkan_kernel_requirement_is_eligible(candidate, request, capability))
      continue;
    if (!preferred || candidate.deterministic_rank < preferred->deterministic_rank)
      preferred = &candidate;
  }
  if (!preferred)
    return std::nullopt;

  // Only full columns with a full grant may consume the ordinary tuning
  // profile. Tail shapes must never evict a measured entry or start probes.
  const auto benchmark = state_->tuning.benchmark_batch_rows;
  auto tuned = !request.partial_n && can_convert && (!benchmark || rows == *benchmark)
      ? tune(TuningScope::OrderedProjection, runtime, source, resident,
             activation.computation_mode, rows, operation, activation, preflight,
             false, policy)
      : QuantizedVulkanTunedVariant{
            select_quantized_vulkan_complete_m_variant(
                source, activation.computation_mode, request.input_storage,
                request.output_storage, rows, operation, *runtime, preferred->kernel),
            activation, QuantizedVulkanGemmTuningDecision::EligibleOnly};
  const bool converted = tuned.variant.active_rows() == rows &&
      tuned.variant.identity().accumulator_storage ==
          QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
  require(!converted || can_convert, "wide prefill selected an unbacked conversion");
  return QuantizedVulkanPrefillProjection{std::move(tuned), converted ? bytes : 0};
}

QuantizedVulkanTunedVariant QuantizedVulkanGemmAuthority::select_tuned_variant(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident, ComputationMode mode,
    std::size_t rows, const QuantizedVulkanOperationSelection &operation,
    VulkanActivationKernelBinding activation, bool preflight,
    bool eligibility_only,
    QuantizedVulkanConvertedInputPolicy converted_input_policy) {
  return tune(TuningScope::PhysicalGemm, runtime, source, resident, mode, rows,
              operation, activation, preflight, eligibility_only,
              converted_input_policy);
}

// A physical caller requires the exact requested M. Only an ordered owner
// retaining one logical output and a bank of tile arguments may choose slices.
QuantizedVulkanTunedVariant QuantizedVulkanGemmAuthority::tune(
    TuningScope scope, const std::shared_ptr<VulkanRuntime> &runtime,
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident, ComputationMode mode,
    std::size_t rows, const QuantizedVulkanOperationSelection &operation,
    VulkanActivationKernelBinding activation, bool preflight,
    bool eligibility_only,
    QuantizedVulkanConvertedInputPolicy converted_input_policy) {
  require(runtime && source && resident && activation.computation_mode == mode,
          "packed GEMM tuning authority is incomplete");
  require(converted_input_policy ==
                  QuantizedVulkanConvertedInputPolicy::FloatingOnly ||
              converted_input_policy ==
                  QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16 ||
              converted_input_policy == QuantizedVulkanConvertedInputPolicy::
                                            QualityQualifiedReusableInt16 ||
              converted_input_policy ==
                  QuantizedVulkanConvertedInputPolicy::ExperimentalInt8,
          "packed GEMM converted-input policy is invalid");
  const auto input_storage = vulkan_activation_storage_mode(activation.input);
  const auto output_storage = vulkan_activation_storage_mode(activation.output);
  // A split-N owner has several readers of one physical input. Until that
  // owner can share a single converted generation, keep its existing legal
  // floating candidate rather than repeating the conversion for each shard.
  if (operation.n_begin != 0 || operation.n_end != source.logical_n())
    converted_input_policy = QuantizedVulkanConvertedInputPolicy::FloatingOnly;
  const bool allow_quality_qualified_int16 =
      allows_quantized_vulkan_quality_int16(converted_input_policy);
  const bool require_reusable_int16 =
      converted_input_policy ==
      QuantizedVulkanConvertedInputPolicy::QualityQualifiedReusableInt16;
  const bool require_experimental_int8 =
      converted_input_policy ==
      QuantizedVulkanConvertedInputPolicy::ExperimentalInt8;
  const auto format = quantized_vulkan_kernel_physical_format(source);
  const bool iq4 = format == QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL ||
                   format == QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS;
  const bool compare_tiles = scope == TuningScope::OrderedProjection;
  const auto select = [&](VulkanActivationKernelBinding binding,
                          std::optional<VulkanKernelId> preferred) {
    const auto physical_rows = compare_tiles && preferred &&
                                       !packed_prefill_kernel(*preferred)
                                   ? kQuantizedVulkanMaximumPhysicalRows : rows;
    auto selected = select_quantized_vulkan_complete_m_variant(
        source, mode, vulkan_activation_storage_mode(binding.input),
        vulkan_activation_storage_mode(binding.output), physical_rows, operation,
        *runtime,
        preferred_tuning_kernel(source, preferred));
    require(!preferred || selected_kernel_id(selected) == *preferred,
            "selected packed candidate differs from requested kernel");
    return selected;
  };
  const auto int16_kernel = quantized_vulkan_int16_kernel_id(format);
  if (!int16_kernel || mode != ComputationMode::Performance ||
      (iq4 && require_experimental_int8))
    return {select(activation, std::nullopt), activation};
  const bool single_candidate_converted_format =
      format != QuantizedVulkanKernelPhysicalFormat::GgufQ5_0;
  const auto wide = rows > kQuantizedVulkanMaximumPhysicalRows &&
                            allow_quality_qualified_int16
                        ? packed_prefill_requirements(format)
                        : std::span<const VulkanKernelRequirement>{};
  const bool wide_packed_prefill = !wide.empty();

  const auto capability = runtime->capability_snapshot();
  // The simple-format floating operation remains available when the optional
  // converted-input candidate cannot be admitted on this device.
  if (!wide_packed_prefill && single_candidate_converted_format &&
      ((!allow_quality_qualified_int16 && !require_experimental_int8) ||
       !capability.integer_dot))
    return {select(activation, std::nullopt), activation};
  const auto selection_request = make_quantized_vulkan_kernel_selection_request(
      source, mode, input_storage, output_storage, rows, operation);
  const auto registry =
      wide_packed_prefill ? wide
      : require_experimental_int8 ? int8_input_requirement_registry(format)
      : single_candidate_converted_format
          ? kvr1_5_vulkan_kernel_requirement_registry(*int16_kernel)
          : q5_0_vulkan_kernel_requirement_registry();
  auto converted_registry = wide_packed_prefill
      ? registry : kvr1_5_vulkan_kernel_requirement_registry(*int16_kernel);
  std::array<VulkanKernelRequirement, 4> m1v_candidates{};
  const bool m1v_candidate_set = rows == 1 && allow_quality_qualified_int16 &&
                                 capability.integer_dot;
  if (m1v_candidate_set) {
    m1v_candidates[0] = converted_registry.front();
    const auto row1 = quantized_vulkan_int16_row1_kernel_id(format);
    require(row1.has_value(),
            "M1V ordinary format lacks a one-row INT16 consumer");
    m1v_candidates[1] =
        kvr1_5_vulkan_kernel_requirement_registry(*row1).front();
    std::size_t count = 2;
    if (const auto local64 =
            quantized_vulkan_int16_row1_local64_kernel_id(format))
      m1v_candidates[count++] =
          kvr1_5_vulkan_kernel_requirement_registry(*local64).front();
    if (const auto local128 =
            quantized_vulkan_int16_row1_local128_kernel_id(format))
      m1v_candidates[count++] =
          kvr1_5_vulkan_kernel_requirement_registry(*local128).front();
    converted_registry =
        std::span<const VulkanKernelRequirement>(m1v_candidates.data(), count);
  }
  auto request = selection_request;
  std::size_t maximum_candidate_alignment =
      std::max<std::size_t>(1, capability.min_storage_buffer_offset_alignment);
  for (const auto &candidate : registry)
    maximum_candidate_alignment =
        std::max(maximum_candidate_alignment,
                 candidate.required_descriptor_alignment_bytes);
  // Stronger incidental arena offsets do not change candidate eligibility.
  const auto normalize_alignment =
      [maximum_candidate_alignment](std::size_t guarantee) {
        return std::min(guarantee, maximum_candidate_alignment);
      };
  request.weight_descriptor_alignment_bytes =
      normalize_alignment(request.weight_descriptor_alignment_bytes);
  request.scale_descriptor_alignment_bytes =
      normalize_alignment(request.scale_descriptor_alignment_bytes);
  request.input_descriptor_alignment_bytes =
      normalize_alignment(request.input_descriptor_alignment_bytes);
  request.bias_descriptor_alignment_bytes =
      normalize_alignment(request.bias_descriptor_alignment_bytes);
  if (!request.has_bias)
    request.bias_descriptor_alignment_bytes = 1;
  request.output_descriptor_alignment_bytes =
      normalize_alignment(request.output_descriptor_alignment_bytes);
  // Profile the schedule separately from a forced complete-M comparison.
  // Revisions in both namespaces follow the compiled family revision.
  constexpr std::uint32_t schedule_revision_base = 1000;
  const auto candidate_revision = compare_tiles
      ? schedule_revision_base + registry.front().candidate_set_revision
      : m1v_candidate_set
      ? (format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_K ? 103U : 102U)
      : registry.front().candidate_set_revision;
  const GemmTuningKey key{runtime->runtime_identity(),
                          runtime->device_uuid(),
                          capability.driver_version,
                          registry.front().kernel_semantic_revision,
                          candidate_revision,
                          format,
                          converted_input_policy,
                          request,
                          activation,
                          state_->tuning.argument_access};
  std::shared_ptr<const GemmTuningEntry> cached;
  {
    std::lock_guard lock(state_->tuning_cache_mutex);
    if (!eligibility_only)
      for (const auto &entry : state_->tuning_entries)
        if (entry->key == key) {
          cached = entry;
          break;
        }
  }
  if (!cached)
    cached =
        state_->tuning_first_use.run({key, preflight, eligibility_only}, [&] {
          {
            std::lock_guard lock(state_->tuning_cache_mutex);
            if (!eligibility_only)
              for (const auto &entry : state_->tuning_entries)
                if (entry->key == key)
                  return entry;
          }

          // Compiled parameter records supply the candidate set. BF16's two
          // bit-compatible implementations are distinct shader parameters; no
          // device name or previously measured winner participates in
          // enumeration.
          std::vector<VulkanActivationKernelBinding> bindings{activation};
          if (const auto alternate =
                  alternate_vulkan_bfloat16_binding(activation, capability))
            bindings.push_back(*alternate);
          std::vector<GemmTuningCandidate> candidates;
          candidates.reserve(
              ((single_candidate_converted_format && !require_experimental_int8
                    ? 1
                    : registry.size()) +
               (allow_quality_qualified_int16 ? converted_registry.size()
                                              : 0)) *
              bindings.size());
          if (!wide_packed_prefill && single_candidate_converted_format &&
              !require_experimental_int8)
            for (const auto &binding : bindings) {
              try {
                const auto variant = select(binding, std::nullopt);
                if (!select_quantized_vulkan_shader_module(variant.identity(),
                                                           binding)
                         .empty())
                  candidates.push_back({selected_kernel_id(variant), binding});
              } catch (const std::invalid_argument &) {
                // An unsupported storage representation is not a candidate.
              }
            }
          else if (!wide_packed_prefill)
            for (const auto &binding : bindings)
              for (const auto &requirement : registry) {
                if (!vulkan_kernel_requirement_is_eligible(
                        requirement, selection_request, capability))
                  continue;
                try {
                  auto variant = select(binding, requirement.kernel);
                  if (select_quantized_vulkan_shader_module(variant.identity(),
                                                            binding)
                          .empty())
                    continue;
                  candidates.push_back({requirement.kernel, binding});
                } catch (const std::invalid_argument &) {
                  // A compiled kernel/representation pairing is not a
                  // candidate.
                }
              }
          if (allow_quality_qualified_int16 &&
              mode == ComputationMode::Performance) {
            for (const auto &binding : bindings)
              for (const auto &requirement : converted_registry) {
                if (require_reusable_int16 &&
                    requirement.kernel ==
                        VulkanKernelId::
                            QuantizedQ5_0Int16DirectInputCooperativeTile64)
                  continue;
                if (!vulkan_kernel_requirement_is_eligible(
                        requirement, selection_request, capability))
                  continue;
                try {
                  auto variant = select(binding, requirement.kernel);
                  if (!select_quantized_vulkan_shader_module(variant.identity(),
                                                             binding)
                           .empty())
                    candidates.push_back({requirement.kernel, binding});
                } catch (const std::invalid_argument &) {
                  if (wide_packed_prefill)
                    throw;
                  // The complete representation must exist on this actual
                  // device.
                }
              }
          }
          // Timing policy does not own the Performance input policy. Choose the
          // canonical eligible converted-input variant before timing or replay,
          // so skipped/incomplete sweeps retain accepted INT16 rather than
          // restoring the floating candidate.
          std::optional<VulkanKernelId> default_kernel;
          if ((allow_quality_qualified_int16 || require_experimental_int8) &&
              mode == ComputationMode::Performance) {
            std::vector<VulkanKernelRequirement> eligible_converted;
            const auto default_registry =
                require_experimental_int8 ? registry : converted_registry;
            for (const auto &requirement : default_registry)
              if (std::any_of(candidates.begin(), candidates.end(),
                              [&](const GemmTuningCandidate &candidate) {
                                return candidate.kernel == requirement.kernel &&
                                       candidate.activation == activation;
                              }))
                eligible_converted.push_back(requirement);
            if (!eligible_converted.empty()) {
              if (m1v_candidate_set) {
                // The M=1 tuning set combines canonical records from distinct
                // kernel registries. Their individual revisions must remain
                // intact, so a single-registry selector cannot rank the set.
                // Retain the old consumer when timing is unavailable.
                default_kernel = eligible_converted.front().kernel;
              } else {
                const auto canonical = select_vulkan_kernel_requirement(
                    eligible_converted, selection_request, capability);
                default_kernel = canonical.requirement().kernel;
              }
            }
          }
          // Use the normal bounded choice, including the real short final
          // tile. Resolve both outside the scratch lock. A probe is never
          // allowed to recursively tune a child or to invent its own policy.
          if (compare_tiles) {
            const auto bounded = [&](std::size_t count,
                                     VulkanActivationKernelBinding binding) {
              return select_tuned_variant(runtime, source, resident, mode, count,
                                          operation, binding, preflight,
                                          eligibility_only, converted_input_policy);
            };
            const auto base = bounded(kQuantizedVulkanMaximumPhysicalRows,
                                      activation);
            GemmTuningCandidate slices{selected_kernel_id(base.variant),
                                       base.activation};
            if (const auto remainder = rows % kQuantizedVulkanMaximumPhysicalRows) {
              const auto tail = bounded(remainder, base.activation);
              slices.tail.emplace(QuantizedVulkanProbeTail{
                  selected_kernel_id(tail.variant), tail.activation});
            }
            candidates.push_back(slices);
          }
          auto fallback = select(activation, default_kernel);
          auto selected_kernel = selected_kernel_id(fallback);
          auto selected_activation = activation;
          require(candidates.size() <= kMaximumQuantizedVulkanTuningCandidates,
                  "packed GEMM diagnostic candidate count is unrepresentable");
          const auto candidate_count =
              static_cast<std::uint8_t>(candidates.size());
          std::size_t completed_rounds = 0, skipped_samples = 0;
          std::size_t warmup_rejections = 0;
          double charged_device_ns = 0;
          bool warmup_selection = false;
          std::vector<std::uint64_t> first_warmup_ticks;
          auto decision =
              QuantizedVulkanGemmTuningDecision::DeterministicCandidate;
          auto recorded_decision = QuantizedVulkanGemmTuningDecision::NotTuned;
          bool selected_override = false;
          std::vector<QuantizedVulkanGemmTuningSample> measured_samples;
          const auto benchmark_rows = state_->tuning.benchmark_batch_rows;
          const bool planned_tuning_row =
              !benchmark_rows || rows == 1 ||
              rows <= state_->tuning.benchmark_verification_rows ||
              rows == (wide_packed_prefill ? *benchmark_rows
                                : std::min(*benchmark_rows,
                                           kQuantizedVulkanMaximumPhysicalRows));
          const bool offline_row = wide_packed_prefill
              ? planned_tuning_row
              : packed_gemm_offline_tuning_row(rows) &&
                    (!benchmark_rows || rows <= *benchmark_rows);
          std::optional<ProbeLayout> layout;
          if (candidates.size() > 1)
            layout.emplace(probe_layout(
                source, operation, rows, activation, candidates,
                capability.min_storage_buffer_offset_alignment, key.argument_access));
          const bool scratch_fits = !layout || !state_->initialized_tuning ||
                                    layout->fits(*state_->initialized_tuning);
          const auto &cache_directory = runtime->startup_cache_directory();
          const bool cache_choice = !cache_directory.empty() && planned_tuning_row &&
              !eligibility_only && state_->tuning.save_path.empty() && state_->tuning.load_path.empty() &&
              candidates.size() > 1;
          const bool report_choice = cache_choice || state_->tuning.verbose ||
              (offline_row && (!state_->tuning.save_path.empty() ||
                               !state_->tuning.load_path.empty()));
          nlohmann::json profile_key;
          nlohmann::json profile_candidates;
          if (report_choice) {
            profile_key = tuning_key_json(key);
            profile_candidates = nlohmann::json::array();
            for (const auto &candidate : candidates)
              profile_candidates.push_back(tuning_candidate_json(candidate));
          }
          bool loaded_startup_choice = false;
          const VulkanStartupCache startup_cache(cache_directory);
          if (cache_choice) {
            if (const auto record = startup_cache.find("gemm-tuning", profile_key);
                record && record->is_object() && record->contains("candidates") &&
                record->at("candidates") == profile_candidates && record->contains("selected")) {
              for (const auto &candidate : candidates) {
                if (tuning_candidate_json(candidate) == record->at("selected")) {
                  selected_kernel = candidate.kernel;
                  selected_activation = candidate.activation;
                  decision = QuantizedVulkanGemmTuningDecision::Replayed;
                  loaded_startup_choice = true;
                  break;
                }
              }
            }
          }
          std::optional<nlohmann::json> recorded_choice;
          if (const auto &table = state_->tuning.shared_table; table && report_choice) {
            std::lock_guard lock(table->mutex);
            const auto found = table->entries.find(profile_key.dump());
            if (found != table->entries.end())
              recorded_choice = found->second;
          }
          const bool placeholder =
              recorded_choice && state_->tuning.save_path.size() &&
              recorded_choice->at("measurement_status") ==
                  tuning_measurement_status(
                      QuantizedVulkanGemmTuningDecision::EligibleOnly);
          if (loaded_startup_choice) {
            recorded_decision = QuantizedVulkanGemmTuningDecision::Measured;
          } else if (offline_row && (!state_->tuning.load_path.empty() ||
                              (recorded_choice && !placeholder))) {
            const auto *record = recorded_choice ? &*recorded_choice : nullptr;
            const char *replay_error = nullptr;
            if (!record)
              replay_error = "packed GEMM tuning table has no exact shape";
            else if (record->at("candidates") != profile_candidates)
              replay_error = "packed GEMM tuning table candidate set differs";
            bool found = false;
            if (!replay_error)
              for (const auto &candidate : candidates)
                if (tuning_candidate_json(candidate) ==
                    record->at("selected")) {
                  selected_kernel = candidate.kernel;
                  selected_activation = candidate.activation;
                  found = true;
                  break;
                }
            if (!replay_error && !found)
              replay_error = "packed GEMM tuning table winner is ineligible";
            if (!replay_error) {
              const auto &recommended = record->at("recommended");
              if (std::none_of(candidates.begin(), candidates.end(),
                               [&](const GemmTuningCandidate &candidate) {
                                 return tuning_candidate_json(candidate) ==
                                        recommended;
                               }))
                replay_error = "packed GEMM tuning table recommendation is ineligible";
            }
            if (!replay_error) {
              std::vector<nlohmann::json> seen_samples;
              for (const auto &sample : record->at("samples")) {
                const auto &identity = sample.at("candidate");
                if (std::none_of(candidates.begin(), candidates.end(),
                                 [&](const GemmTuningCandidate &candidate) {
                                   return tuning_candidate_json(candidate) ==
                                          identity;
                                 }) ||
                    std::find(seen_samples.begin(), seen_samples.end(),
                              identity) != seen_samples.end()) {
                  replay_error = "packed GEMM tuning table sample is ineligible";
                  break;
                }
                seen_samples.push_back(identity);
              }
            }
            if (!replay_error) {
              recorded_decision = *parse_tuning_measurement_status(
                  record->at("measurement_status").get<std::string>());
              const auto sample_count = record->at("samples").size();
              if (((recorded_decision == QuantizedVulkanGemmTuningDecision::Measured ||
                    recorded_decision == QuantizedVulkanGemmTuningDecision::MeasuredPrefix) &&
                   (candidates.size() <= 1 ||
                    sample_count != candidates.size())) ||
                  (recorded_decision == QuantizedVulkanGemmTuningDecision::
                                            DeterministicCandidate &&
                   (candidates.size() != 1 || sample_count != 0)) ||
                  ((recorded_decision ==
                        QuantizedVulkanGemmTuningDecision::TimingUnavailable ||
                    recorded_decision ==
                        QuantizedVulkanGemmTuningDecision::EligibleOnly) &&
                   sample_count != 0) ||
                  ((recorded_decision ==
                        QuantizedVulkanGemmTuningDecision::BudgetExhausted ||
                    recorded_decision ==
                        QuantizedVulkanGemmTuningDecision::MeasurementFailed) &&
                   sample_count >= candidates.size()))
                replay_error = "packed GEMM tuning table measurement status differs";
            }
            if (replay_error && preflight)
              throw QuantizedVulkanTuningProfileError(replay_error);
            decision = replay_error
                           ? QuantizedVulkanGemmTuningDecision::ReplayRejected
                           : QuantizedVulkanGemmTuningDecision::Replayed;
            if (replay_error) {
              // A later provenance check can invalidate an otherwise
              // eligible override. Publish only the canonical choice.
              selected_kernel = selected_kernel_id(fallback);
              selected_activation = activation;
              try {
                std::osyncstream(std::cerr)
                    << replay_error << "; using deterministic candidate\n";
              } catch (const std::exception &) {
                // A diagnostic sink cannot strand an already admitted cohort.
              }
            } else {
              selected_override =
                  record->at("selected") != record->at("recommended");
              for (const auto &sample : record->at("samples")) {
                const auto &identity = sample.at("candidate");
                const auto found_sample = std::find_if(
                    candidates.begin(), candidates.end(),
                    [&](const GemmTuningCandidate &candidate) {
                      return tuning_candidate_json(candidate) == identity;
                    });
                measured_samples.push_back(
                    {found_sample->kernel, found_sample->activation,
                     sample.at("median_device_ticks").get<std::uint64_t>()});
              }
            }
          } else if (eligibility_only || !scratch_fits ||
                     ((!state_->tuning.save_path.empty() ||
                       !state_->tuning.load_path.empty()) &&
                      !offline_row) ||
                     (state_->tuning.save_path.empty() && !planned_tuning_row)) {
            decision = QuantizedVulkanGemmTuningDecision::EligibleOnly;
          } else if (candidates.size() > 1 &&
                     capability.timestamp_availability ==
                         VulkanTimestampAvailability::Supported) {
            // One owner per tuning arena. Child choices have already been
            // resolved. Release the leases before publishing the result.
            std::lock_guard tuning_lock(state_->tuning_scratch_mutex);
            ProbeWorkspace workspace(runtime, *layout, activation, candidates.size(),
                                     state_->initialized_tuning.get());
            // The first command initializes the shared device operands.
            // Only the round boundary returns to the host for timestamps,
            // candidate elimination and the budget check.
            auto sweep = measure_quantized_vulkan_candidates(
                candidates.size(), state_->tuning, capability.timestamp_period,
                [&](std::span<const std::size_t> order, std::span<std::uint64_t> ticks) {
                  if (measure_probe_round(runtime, source, resident, operation,
                                          rows, *layout, workspace, candidates,
                                          order, ticks))
                    return true;
                  std::osyncstream(std::cerr)
                      << "packed GEMM tuning round unavailable: candidates=" << order.size()
                      << " rows=" << rows << '\n';
                  return false;
                });
            first_warmup_ticks = std::move(sweep.first_warmup_ticks);
            decision = sweep.decision;
            charged_device_ns = static_cast<double>(sweep.charged_device_ns);
            completed_rounds = sweep.completed_rounds;
            skipped_samples = sweep.skipped_samples;
            warmup_rejections = sweep.warmup_rejections;
            using Decision = QuantizedVulkanGemmTuningDecision;
            // After an expensive first round a zero-score budget stop
            // must not bring back a kernel just rejected as an outlier.
            if (decision == Decision::BudgetExhausted && warmup_rejections) {
              for (std::size_t i = 0; i < candidates.size(); ++i) {
                if (sweep.rejected_in_warmup[i] &&
                    candidates[i].kernel == selected_kernel &&
                    candidates[i].activation == selected_activation) {
                  const auto &survivor = candidates[*sweep.fastest_warmup];
                  selected_kernel = survivor.kernel;
                  selected_activation = survivor.activation;
                  warmup_selection = true;
                  break;
                }
              }
            }
            if (decision == Decision::Measured || decision == Decision::MeasuredPrefix) {
              std::optional<std::uint64_t> best;
              for (std::size_t index = 0; index < candidates.size(); ++index) {
                if (!sweep.medians[index])
                  continue;
                const auto median = *sweep.medians[index];
                const auto &candidate = candidates[index];
                measured_samples.push_back(
                    {candidate.kernel, candidate.activation, median});
                if (!best || median < *best ||
                    (median == *best && candidate.kernel < selected_kernel)) {
                  best = median;
                  selected_kernel = candidate.kernel;
                  selected_activation = candidate.activation;
                }
              }
              require(best.has_value(), "packed tuning discarded every candidate");
            }
          } else if (candidates.size() > 1) {
            decision = QuantizedVulkanGemmTuningDecision::TimingUnavailable;
          }
          if (!loaded_startup_choice && state_->tuning.load_path.empty() &&
              (!recorded_choice || placeholder))
            recorded_decision = decision;
          const bool measured =
              decision == QuantizedVulkanGemmTuningDecision::Measured ||
              decision == QuantizedVulkanGemmTuningDecision::MeasuredPrefix ||
              (decision == QuantizedVulkanGemmTuningDecision::Replayed &&
               !measured_samples.empty() &&
               (recorded_decision == QuantizedVulkanGemmTuningDecision::Measured ||
                recorded_decision == QuantizedVulkanGemmTuningDecision::MeasuredPrefix));
          const auto candidate_identity = [&](VulkanKernelId kernel,
                                              VulkanActivationKernelBinding binding) {
            const auto found = std::ranges::find_if(
                candidates, [&](const auto &item) {
                  return item.kernel == kernel && item.activation == binding;
                });
            require(found != candidates.end(), "packed tuning winner is absent");
            return tuning_candidate_json(*found);
          };
          // A shorter, budget-limited comparison is usable for this service.
          // Let a later startup spend its own budget on a full comparison.
          if (cache_choice && decision == QuantizedVulkanGemmTuningDecision::Measured)
            startup_cache.store("gemm-tuning", profile_key,
                {{"candidates", profile_candidates},
                 {"selected", candidate_identity(selected_kernel, selected_activation)}});
          if (report_choice) {
            nlohmann::json profile_samples = nlohmann::json::array();
            for (const auto &sample : measured_samples)
              profile_samples.push_back(
                  {{"candidate",
                    candidate_identity(sample.kernel, sample.activation)},
                   {"median_device_ticks", sample.median_device_ticks}});
            nlohmann::json record =
                recorded_choice && !placeholder
                    ? *recorded_choice
                    : nlohmann::json{
                          {"schema", 4},
                          {"key", profile_key},
                          {"candidates", profile_candidates},
                          {"samples", profile_samples},
                          {"measurement_status",
                           tuning_measurement_status(decision)},
                          {"recommended",
                           candidate_identity(selected_kernel, selected_activation)},
                          {"selected",
                           candidate_identity(selected_kernel, selected_activation)}};
            if (decision == QuantizedVulkanGemmTuningDecision::MeasuredPrefix)
              record["completed_rounds"] = completed_rounds;
            if (!state_->tuning.save_path.empty() && offline_row) {
              // File transaction and its in-memory index share one independent
              // lock; scratch tuning and unrelated cached-key lookup never hold
              // it.
              auto &table = *state_->tuning.shared_table;
              std::lock_guard profile_lock(table.mutex);
              const auto profile_identity = profile_key.dump();
              const auto current =
                  table.entries.find(profile_identity);
              const bool current_placeholder =
                  current != table.entries.end() &&
                  current->second.at("measurement_status") ==
                      tuning_measurement_status(
                          QuantizedVulkanGemmTuningDecision::EligibleOnly);
              if (current_placeholder && current->second != record) {
                // Replace one eligibility placeholder through an atomic file
                // rewrite. A failed write leaves both the prior table and
                // in-memory choice intact.
                auto next = table.entries;
                next[profile_identity] = record;
                const auto temporary = state_->tuning.save_path + ".rewrite";
                {
                  std::ofstream output(temporary, std::ios::trunc);
                  for (const auto &[_, row] : next)
                    output << row.dump() << '\n';
                  if (!output.flush())
                    throw QuantizedVulkanTuningProfileError(
                        "packed GEMM tuning table write failed");
                }
                try {
                  std::filesystem::rename(temporary, state_->tuning.save_path);
                } catch (const std::filesystem::filesystem_error &) {
                  throw QuantizedVulkanTuningProfileError(
                      "packed GEMM tuning table write failed");
                }
                table.entries.swap(next);
              } else if (current == table.entries.end()) {
                auto [entry, inserted] = table.entries.emplace(
                    profile_identity, record);
                if (inserted) {
                  std::ofstream output(state_->tuning.save_path, std::ios::app);
                  if (!(output << record.dump() << '\n') || !output.flush()) {
                    table.entries.erase(entry);
                    throw QuantizedVulkanTuningProfileError(
                        "packed GEMM tuning table write failed");
                  }
                }
              }
            }
            if (state_->tuning.verbose) {
              try {
                std::osyncstream(std::cerr)
                    << "Packed GEMM tuning "
                    << nlohmann::json{{"decision",
                                       static_cast<unsigned>(decision)},
                                      {"recorded_measurement_status",
                                       tuning_measurement_status(
                                           recorded_decision)},
                                      {"selected_override", selected_override},
                                      {"completed_rounds", completed_rounds},
                                      {"skipped_samples", skipped_samples},
                                      {"warmup_rejections", warmup_rejections},
                                      {"per_shape_budget_ns", state_->tuning.per_shape_budget.count()},
                                      {"charged_device_ns", charged_device_ns},
                                      {"timestamp_period_ns", capability.timestamp_period},
                                      {"first_warmup_device_ticks", first_warmup_ticks},
                                      {"record", record}}
                           .dump()
                    << '\n';
              } catch (const std::exception &) {
                // Diagnostic output is not an execution authority.
              }
            }
          }
          // Report only a resolved first-use choice. In-memory reuse does not
          // enter this callback; reporting must not enable profile lookup or
          // scratch measurements, and eligibility inventory is not a winner.
          // Surface changing dimensions instead of repeating the full device,
          // revision and alignment key, which remains in verbose/profile output.
          if (!eligibility_only && execution_diagnostic_logging_enabled()) {
            try {
              const auto &identity = vulkan_kernel_identity(selected_kernel);
              const bool selection_fallback =
                  decision == QuantizedVulkanGemmTuningDecision::TimingUnavailable ||
                  decision == QuantizedVulkanGemmTuningDecision::BudgetExhausted ||
                  decision == QuantizedVulkanGemmTuningDecision::MeasurementFailed ||
                  decision == QuantizedVulkanGemmTuningDecision::ReplayRejected;
              const auto record = nlohmann::json{
                         {"operation", "quantized_gemm"},
                         {"severity", selection_fallback ? "warning" : "info"},
                         {"selection_fallback", selection_fallback},
                         {"selection_count", 1},
                         {"completed_rounds", completed_rounds},
                         {"skipped_samples", skipped_samples},
                         {"warmup_rejections", warmup_rejections},
                         {"per_shape_budget_ns", state_->tuning.per_shape_budget.count()},
                         {"charged_device_ns", charged_device_ns},
                         {"runtime", key.runtime_identity},
                         {"device", runtime->physical_device_name()},
                         {"rows", key.request.rows},
                         {"k", key.request.k},
                         {"n", key.request.n},
                         {"physical_format", static_cast<std::uint32_t>(
                                                 key.physical_format)},
                         {"kernel_id", static_cast<std::uint32_t>(selected_kernel)},
                         {"kernel_name", identity.name()},
                         {"physical_rows", compare_tiles && !packed_prefill_kernel(selected_kernel)
                                               ? kQuantizedVulkanMaximumPhysicalRows
                                               : rows},
                         {"selected_activation", tuning_binding_json(selected_activation)},
                         {"source", decision == QuantizedVulkanGemmTuningDecision::Replayed
                                        ? "saved_profile"
                                        : measured ? "measured"
                                        : warmup_selection ? "warmup" : "deterministic"},
                         {"measurement_status", tuning_measurement_status(
                              decision == QuantizedVulkanGemmTuningDecision::Replayed
                                  ? recorded_decision : decision)},
                         {"candidate_count", candidate_count}};
              const auto line = "TUNING_SELECTED " + record.dump() + "\n";
              if (diagnostic_record_sink.load(std::memory_order_acquire))
                emit_diagnostic_record(line);
              else
                std::osyncstream(std::cerr) << line;
            } catch (const std::exception &) {
              // Logging is not a selection or execution authority.
            }
          }
          auto entry = std::make_shared<const GemmTuningEntry>(GemmTuningEntry{
              key,
              {key.runtime_identity, key.device_uuid, key.driver_version,
               key.kernel_semantic_revision, key.candidate_set_revision,
               key.request, key.requested_activation, selected_kernel,
               selected_activation, std::move(measured_samples), measured,
               decision, recorded_decision, selected_override,
               candidate_count, completed_rounds, skipped_samples, warmup_rejections}});
          {
            std::lock_guard lock(state_->tuning_cache_mutex);
            if (!eligibility_only) {
              if (state_->tuning_entries.size() <
                  state_->tuning.cached_shape_classes) {
                state_->tuning_entries.push_back(entry);
              } else {
                state_->tuning_entries[state_->next_tuning_entry] = entry;
                state_->next_tuning_entry = (state_->next_tuning_entry + 1) %
                                            state_->tuning_entries.size();
              }
            }
          }
          return entry;
        });
  return {select(cached->observation.selected_activation,
                 cached->observation.selected_kernel),
          cached->observation.selected_activation, cached->observation.decision,
          cached->observation.candidate_count};
}

std::vector<QuantizedVulkanGemmTuningObservation>
QuantizedVulkanGemmAuthority::tuning_observations() const {
  std::lock_guard lock(state_->tuning_cache_mutex);
  std::vector<QuantizedVulkanGemmTuningObservation> observations;
  observations.reserve(state_->tuning_entries.size());
  for (const auto &entry : state_->tuning_entries)
    observations.push_back(entry->observation);
  return observations;
}

// Frame geometry belongs to the canonical projection owner, not each caller's
// workspace budget. Additional words name independent producer/count roots.
std::size_t quantized_vulkan_gemm_argument_frame_bytes(
    const QuantizedVulkanGemmSpec &spec) {
  require(bool(spec.variant), "packed invocation has no selected variant");
  return kQuantizedVulkanGemmMaximumArgumentFrameBytes;
}

PreparedQuantizedVulkanGemm QuantizedVulkanGemmAuthority::prepare(
    QuantizedVulkanGemmSpec spec, const VulkanBufferSlice *invocation_arguments,
    PreparedQuantizedVulkanGemm *reusable) {
  require(invocation_arguments != nullptr,
          "packed projection requires a caller-owned BDA argument frame");
  require(!reusable || !reusable->impl_ || reusable->has_reusable_resources(),
          "packed physical reuse source still has an invocation reader");
  require(spec.runtime && spec.source && spec.resident_weight && spec.variant &&
              spec.operation_identity != 0 && spec.completion_route,
          "Q4.2 operation authority is incomplete");
  require(!spec.silu_int16_input_fusion ||
              spec.logical_rows <= spec.variant.active_rows(),
          "fused SiLU conversion does not support logical row tiling");
  if (spec.logical_rows > spec.variant.active_rows())
    return prepare_row_tiles(std::move(spec), invocation_arguments);
  require(!spec.logical_rows || spec.logical_rows == spec.variant.active_rows(),
          "Q4.2 logical row authority is inconsistent");
  const auto device_row_capacity = spec.variant.active_rows();
  return prepare_physical(std::move(spec), false, 0, device_row_capacity,
                          invocation_arguments, reusable);
}

namespace {

// Validates the existing packed operation before reservations or GPU resource
// acquisition. Only immutable shape/selection/model-payload metadata escapes;
// current TensorHandles and their physical claims stay with the caller. This
// is also the validation boundary for subsequent current-operand rebinding,
// rather than a second packed preparation or numerical-selection mechanism.
class ValidatedQuantizedProjection final {
public:
  const QuantizedVulkanCompleteMVariantIdentity variant;
  const bool device_active_rows;
  const VulkanKernelId selected_kernel;
  const bool q8act1;
  const bool direct_int16_input;
  const bool int16_block32;
  const bool fused_silu_int16;
  const TensorDType input_dtype;
  const TensorDType output_dtype;
  const std::optional<QuantizedVulkanFourBitPaletteLayout> palette_layout;
  const FormatGeometry geometry;
  const DescriptorPlan descriptors;
  const std::size_t operation_descriptor_count;
  const std::size_t m;
  const std::size_t k;
  const std::size_t n;
  const bool capture_consumer_integer_partials;
  const VulkanDeviceBuffer weight;
  const std::size_t weight_offset;
  const std::size_t logical_weight_bytes;
  const std::size_t physical_weight_bytes;
  const VulkanDeviceBuffer scale;
  const std::size_t scale_offset;
  const std::size_t logical_scale_bytes;
  const std::size_t physical_scale_bytes;
  const std::size_t input_bytes;
  const std::size_t output_bytes;
  const std::size_t bias_bytes;
};

ValidatedQuantizedProjection
validate_quantized_projection(const QuantizedVulkanGemmSpec &spec,
                              bool row_tile_child, std::size_t device_row_begin,
                              std::size_t device_row_capacity) {
  const auto variant = spec.variant.identity();
  const bool device_active_rows = spec.device_active_rows.has_value();
  const auto selected_kernel =
      device_active_rows ? device_active_row_kernel_id(variant.physical_format)
                         : selected_kernel_id(spec.variant);
  const bool q8act1 =
      is_converted_input_accumulator(variant.accumulator_storage);
  const bool direct_int16_input = variant.accumulator_storage ==
                                  QuantizedVulkanAccumulatorStorageKind::
                                      WorkgroupQuantizedInputInt16Float32;
  const bool int16_block32 =
      variant.accumulator_storage ==
      QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
  const bool fused_silu_int16 = spec.silu_int16_input_fusion.has_value();
  require(variant.computation_mode == spec.activation.computation_mode &&
              variant.complete_m_semantic_revision ==
                  kQuantizedVulkanCompleteMSemanticRevision,
          "Q4.2 floating-point or complete-M authority is invalid");
  const auto input_dtype = activation_dtype(spec.activation.input);
  const auto output_dtype = activation_dtype(spec.activation.output);
  require(spec.activation.input_element_bytes ==
                  tensor_dtype_size(input_dtype) &&
              spec.activation.output_element_bytes ==
                  tensor_dtype_size(output_dtype) &&
              (spec.activation.input == spec.activation.output ||
               spec.activation.input ==
                   VulkanActivationStorageImplementation::Float32 ||
               spec.activation.output ==
                   VulkanActivationStorageImplementation::Float32),
          "quantized Vulkan activation binding is invalid");
  const auto palette_layout = spec.source.four_bit_palette_layout();
  const auto geometry =
      format_geometry(variant.physical_format, palette_layout);
  const auto descriptors = descriptor_plan(
      geometry, variant,
      spec.deferred_batch_role != QuantizedVulkanDeferredBatchRole::None &&
          spec.maximum_deferred_rows > 1);
  const auto operation_descriptor_count =
      descriptors.count + static_cast<std::size_t>(device_active_rows);
  const auto m = spec.variant.active_rows();
  require(!device_active_rows ||
              (!q8act1 && !direct_int16_input && !int16_block32 &&
               !fused_silu_int16 && spec.members.empty() &&
               !spec.host_bridge_scratch &&
               spec.activation.input ==
                   VulkanActivationStorageImplementation::Float32 &&
               spec.activation.output ==
                   VulkanActivationStorageImplementation::Float32 &&
               !spec.input.storage()->is_host_storage() &&
               !spec.output.storage()->is_host_storage() &&
               device_row_begin < device_row_capacity &&
               m <= device_row_capacity - device_row_begin),
          "device-active packed GEMM is ineligible");
  const auto k = spec.source.logical_k();
  const auto n = spec.source.logical_n();
  const bool capture_consumer_integer_partials =
      spec.test_control &&
      !spec.test_control->consumer_integer_partials_readback.empty();
  require(m != 0 && m <= variant.row_capacity && k != 0 && n != 0 &&
              spec.n_begin < spec.n_end && spec.n_end <= n,
          "Q4.2 logical geometry is invalid");
  require(!q8act1 ||
              (variant.computation_mode == ComputationMode::Performance &&
               (int16_block32 ? is_int16_input_kernel(selected_kernel)
                              : is_int8_input_kernel(selected_kernel))),
          "packed converted input requires a matching Performance kernel");
  require(!fused_silu_int16 ||
              (int16_block32 && !row_tile_child &&
               (spec.deferred_batch_role ==
                    QuantizedVulkanDeferredBatchRole::None ||
                (m == 1 && spec.members.empty() &&
                 spec.deferred_batch_role ==
                     QuantizedVulkanDeferredBatchRole::FfnDown)) &&
               spec.activation.input ==
                   VulkanActivationStorageImplementation::Float32 &&
               !spec.input.storage()->is_host_storage()),
          "fused SiLU INT16 conversion is ineligible");
  const auto operation_selection = make_quantized_vulkan_operation_selection(
      spec.source, spec.resident_weight, spec.input, spec.bias, spec.output,
      spec.input_row_stride_elements, spec.output_row_stride_elements,
      spec.n_begin, spec.n_end,
      spec.host_bridge_scratch ? &*spec.host_bridge_scratch : nullptr);
  require(spec.variant.authenticates_source(spec.source) &&
              spec.variant.authenticates_operation(operation_selection),
          "Q4.2 variant source or operation selection authority is invalid");
  require(spec.resident_weight.authenticates(
              spec.source, spec.resident_weight.pipeline_semantic_revision(),
              *spec.runtime) &&
              spec.resident_weight.pipeline_semantic_revision() != 0,
          "Q4.2 resident weight authority is invalid");
  require(
      spec.source.payload_count() == (geometry.has_scale_payload ? 2U : 1U) &&
          spec.resident_weight.payload_count() == spec.source.payload_count() &&
          (!geometry.has_scale_payload ||
           (spec.source.format(0) ==
                QuantizedVulkanPhysicalFormat::Mxfp4E2m1Blocks &&
            spec.source.role(0) == QuantizedVulkanPayloadRole::Mxfp4Blocks &&
            spec.source.format(1) ==
                QuantizedVulkanPhysicalFormat::Mxfp4E8m0Scales &&
            spec.source.role(1) == QuantizedVulkanPayloadRole::Mxfp4Scales)),
      "quantized Vulkan source payload topology is invalid");
  require(spec.variant.authenticates_device(
              selected_quantized_vulkan_device(*spec.runtime)),
          "Q4.2 variant runtime/device authority is invalid");
  const bool prefill_matrix = is_packed_prefill_matrix_kernel(selected_kernel);
  const bool uses_kernel_selection =
      q8act1 || direct_int16_input || prefill_matrix ||
      (variant.physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
       variant.accumulator_storage ==
           QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32);
  if (uses_kernel_selection) {
    const auto *selection = spec.variant.kernel_selection();
    const auto request = make_quantized_vulkan_kernel_selection_request(
        spec.source, variant.computation_mode, variant.activation_storage,
        variant.output_activation_storage, m, operation_selection);
    const auto registry =
        (int16_block32 || direct_int16_input || prefill_matrix)
            ? kvr1_5_vulkan_kernel_requirement_registry(selected_kernel)
        : q8act1 ? int8_input_requirement_registry(variant.physical_format)
                 : q5_0_vulkan_kernel_requirement_registry();
    require(selection &&
                selection->validates(request, registry,
                                     spec.runtime->capability_snapshot()),
            "Q5_0 Vulkan kernel selection authority is invalid");
  } else {
    require(spec.variant.kernel_selection() == nullptr,
            "generic Vulkan operation has a Q5_0 selection authority");
  }
  const auto &weight = spec.resident_weight.device_buffer(0);
  const auto weight_offset = spec.resident_weight.destination_offset(0);
  const auto logical_weight_bytes =
      spec.resident_weight.logical_payload_bytes(0);
  const auto physical_weight_bytes =
      spec.resident_weight.physical_payload_bytes(0);
  require(weight.runtime() == spec.runtime &&
              weight.place() == spec.runtime->place() &&
              (weight.usage() & vk::BufferUsageFlagBits::eStorageBuffer) &&
              weight_offset <= static_cast<std::size_t>(weight.size()) &&
              physical_weight_bytes <=
                  static_cast<std::size_t>(weight.size()) - weight_offset,
          "Q4.2 resident weight storage is invalid");
  VulkanDeviceBuffer scale;
  std::size_t scale_offset = 0;
  std::size_t logical_scale_bytes = 0;
  std::size_t physical_scale_bytes = 0;
  if (geometry.has_scale_payload) {
    scale = spec.resident_weight.device_buffer(1);
    scale_offset = spec.resident_weight.destination_offset(1);
    logical_scale_bytes = spec.resident_weight.logical_payload_bytes(1);
    physical_scale_bytes = spec.resident_weight.physical_payload_bytes(1);
    require(scale.runtime() == spec.runtime &&
                scale.place() == spec.runtime->place() &&
                (scale.usage() & vk::BufferUsageFlagBits::eStorageBuffer) &&
                scale_offset <= static_cast<std::size_t>(scale.size()) &&
                physical_scale_bytes <=
                    static_cast<std::size_t>(scale.size()) - scale_offset,
            "quantized Vulkan resident scale storage is invalid");
  }

  const auto input_elements = checked_row_extent(
      m, spec.input_row_stride_elements, k, "Q4.2 input extent is invalid");
  const auto output_elements = checked_row_extent(
      m, spec.output_row_stride_elements, n, "Q4.2 output extent is invalid");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "Q4.2 input byte extent overflow");
  const auto output_bytes =
      checked_multiply(output_elements, spec.activation.output_element_bytes,
                       "Q4.2 output byte extent overflow");
  const auto bias_bytes =
      checked_multiply(n, sizeof(float), "Q4.2 bias byte extent overflow");
  validate_tensor(spec.input, input_bytes, input_dtype,
                  "Q4.2 input binding is invalid");
  validate_tensor(spec.output, output_bytes, output_dtype,
                  "Q4.2 output binding is invalid");
  if (spec.bias)
    validate_tensor(*spec.bias, bias_bytes, TensorDType::Float32,
                    "Q4.2 bias binding is invalid");
  return {variant,
          device_active_rows,
          selected_kernel,
          q8act1,
          direct_int16_input,
          int16_block32,
          fused_silu_int16,
          input_dtype,
          output_dtype,
          palette_layout,
          geometry,
          descriptors,
          operation_descriptor_count,
          m,
          k,
          n,
          capture_consumer_integer_partials,
          weight,
          weight_offset,
          logical_weight_bytes,
          physical_weight_bytes,
          std::move(scale),
          scale_offset,
          logical_scale_bytes,
          physical_scale_bytes,
          input_bytes,
          output_bytes,
          bias_bytes};
}

} // namespace

// Reserves one compiled tile before it can be encoded; child tiles borrow the
// parent's command/fence and therefore never acquire redundant queue owners.
PreparedQuantizedVulkanGemm QuantizedVulkanGemmAuthority::prepare_physical(
    QuantizedVulkanGemmSpec spec, bool row_tile_child,
    std::size_t device_row_begin, std::size_t device_row_capacity,
    const VulkanBufferSlice *arguments, PreparedQuantizedVulkanGemm *reusable) {
  const auto [variant, device_active_rows, selected_kernel, q8act1,
              direct_int16_input, int16_block32, fused_silu_int16, input_dtype,
              output_dtype, palette_layout, geometry, descriptors,
              native_descriptor_count, m, k, n,
              capture_consumer_integer_partials, weight, weight_offset,
              logical_weight_bytes, physical_weight_bytes, scale, scale_offset,
              logical_scale_bytes, physical_scale_bytes, input_bytes,
              output_bytes, bias_bytes] =
      validate_quantized_projection(spec, row_tile_child, device_row_begin,
                                    device_row_capacity);
  // Every admitted packed projection uses one complete BDA frame. The
  // ordinary validator above still owns numerical format/kernel eligibility.
  const auto argument_frame_bytes =
      quantized_vulkan_gemm_argument_frame_bytes(spec);
  require(!spec.invocation_root_published_in_primary ||
              spec.invocation_argument_root.has_value(),
          "GPU-published argument root requires a selected root");
  if (spec.invocation_argument_root)
    validate_invocation_argument_root(*spec.invocation_argument_root,
                                      spec.runtime);
  if (arguments)
    validate_invocation_argument_bank(*arguments, spec.runtime,
                                      argument_frame_bytes /
                                          (2 * sizeof(std::uint32_t)));
  const bool reads_arguments = true;
  const auto operation_descriptor_count =
      native_descriptor_count + static_cast<std::size_t>(reads_arguments);
  const std::optional<VulkanBufferSlice> argument_bank =
      reads_arguments
          ? std::optional<VulkanBufferSlice>{{arguments->place,
                                              arguments->buffer,
                                              arguments->offset_bytes,
                                              argument_frame_bytes,
                                              arguments->retained_storage}}
          : std::nullopt;
  // Full contiguous FP32 output is write-only. Partial shards, row padding
  // and packed 16-bit neighbor stores still require the old output bytes.
  const bool preserve_host_output = output_dtype != TensorDType::Float32 ||
                                    spec.n_begin != 0 || spec.n_end != n ||
                                    spec.output_row_stride_elements != n;
  // Validate the complete borrowed physical pair before publishing a slot.
  // Its extents/usage still pass the canonical binding and transfer owners;
  // the pair supplies storage, not logical input or publication authority.
  std::optional<std::pair<DeviceBinding, DeviceBinding>> bridge_scratch;
  if (spec.host_bridge_scratch) {
    bridge_scratch.emplace(
        bind_device(spec.host_bridge_scratch->input, input_bytes, spec.runtime,
                    input_dtype, "Q4.2 host bridge input scratch is invalid"),
        bind_device(spec.host_bridge_scratch->output, output_bytes,
                    spec.runtime, output_dtype,
                    "Q4.2 host bridge output scratch is invalid"));
    require((bridge_scratch->first.buffer.usage() &
             vk::BufferUsageFlagBits::eTransferDst) &&
                (!preserve_host_output ||
                 (bridge_scratch->second.buffer.usage() &
                  vk::BufferUsageFlagBits::eTransferDst)) &&
                (bridge_scratch->second.buffer.usage() &
                 vk::BufferUsageFlagBits::eTransferSrc),
            "Q4.2 host bridge scratch transfer usage is invalid");
    if (spec.host_bridge_scratch->input_staging.is_valid())
      validate_tensor(spec.host_bridge_scratch->input_staging, input_bytes,
                      input_dtype, "Q4.2 host bridge input staging is invalid");
    if (spec.host_bridge_scratch->output_staging.is_valid())
      validate_tensor(spec.host_bridge_scratch->output_staging, output_bytes,
                      output_dtype,
                      "Q4.2 host bridge output staging is invalid");
    require(spec.host_bridge_scratch->input_staging.is_valid() ==
                    spec.host_bridge_scratch->output_staging.is_valid() &&
                (!spec.host_bridge_scratch->input_staging.is_valid() ||
                 (spec.host_bridge_scratch->input_staging.memory_kind() ==
                      TensorMemoryKind::GpuStaging &&
                  spec.host_bridge_scratch->output_staging.memory_kind() ==
                      TensorMemoryKind::GpuStaging)),
            "Q4.2 host bridge transfer staging is incomplete");
  }
  std::vector<std::pair<DeviceBinding, DeviceBinding>> member_bindings;
  std::size_t copied_input_members = 0;
  std::size_t direct_input_members = 0;
  std::size_t direct_output_members = 0;
  if (!spec.members.empty()) {
    require(spec.input_row_stride_elements == k &&
                spec.output_row_stride_elements == n &&
                !spec.input.storage()->is_host_storage() &&
                !spec.output.storage()->is_host_storage(),
            "Q4.2 physical batch storage is invalid");
    const auto &packed_input_buffer = spec.input.storage()->vulkan_buffer();
    const auto &packed_output_buffer = spec.output.storage()->vulkan_buffer();
    require(static_cast<bool>(packed_output_buffer.usage() &
                              vk::BufferUsageFlagBits::eTransferSrc),
            "Q4.2 physical batch transfer usage is invalid");
    member_bindings.reserve(spec.members.size());
    std::size_t expected_row_begin = 0;
    for (const auto &member : spec.members) {
      const bool direct_output =
          member.output_mode == QuantizedVulkanGemmMemberOutput::DirectAffine;
      const bool direct_input =
          member.input_mode == QuantizedVulkanGemmMemberInput::DirectAffine;
      require(member.packed_row_begin == expected_row_begin &&
                  member.packed_row_end > member.packed_row_begin &&
                  member.packed_row_end <= m,
              "non-contiguous physical batch rows");
      const auto member_rows = member.packed_row_end - member.packed_row_begin;
      const auto member_input_bytes = checked_multiply(
          checked_multiply(member_rows, k, "Q4.2 batch input extent overflows"),
          spec.activation.input_element_bytes,
          "Q4.2 batch input bytes overflow");
      const auto member_output_bytes = checked_multiply(
          checked_multiply(member_rows, n,
                           "Q4.2 batch output extent overflows"),
          spec.activation.output_element_bytes,
          "Q4.2 batch output bytes overflow");
      auto member_input =
          bind_device(member.input, member_input_bytes, spec.runtime,
                      input_dtype, "Q4.2 batch input binding is invalid");
      auto member_output =
          bind_device(member.output, member_output_bytes, spec.runtime,
                      output_dtype, "Q4.2 batch output binding is invalid");
      const auto expected_input_offset = checked_add(
          spec.input.offset_bytes(),
          checked_multiply(
              checked_multiply(member.packed_row_begin, k,
                               "Q4.2 direct input row offset overflows"),
              spec.activation.input_element_bytes,
              "Q4.2 direct input byte offset overflows"),
          "Q4.2 direct input binding offset overflows");
      const auto expected_output_offset = checked_add(
          spec.output.offset_bytes(),
          checked_multiply(
              checked_multiply(member.packed_row_begin, n,
                               "Q4.2 direct output row offset overflows"),
              spec.activation.output_element_bytes,
              "Q4.2 direct output byte offset overflows"),
          "Q4.2 direct output binding offset overflows");
      const bool exact_direct_output =
          member_output.buffer.storage_identity() ==
              spec.output.storage()->vulkan_buffer().storage_identity() &&
          member.output.offset_bytes() == expected_output_offset &&
          member.output.desc().byte_size == member_output_bytes &&
          member.output.accessible_size_bytes() == member_output_bytes;
      const bool exact_direct_input =
          member_input.buffer.storage_identity() ==
              spec.input.storage()->vulkan_buffer().storage_identity() &&
          member.input.offset_bytes() == expected_input_offset &&
          member.input.desc().byte_size == member_input_bytes &&
          member.input.accessible_size_bytes() == member_input_bytes;
      require(!direct_input || exact_direct_input,
              "Q4.2 direct input is not its exact affine row range");
      require(!direct_input ||
                  (spec.packed_input_generation &&
                   member.input_generation == spec.packed_input_generation),
              "Q4.2 direct input generation is invalid");
      require(!spec.packed_input_generation ||
                  member.input_generation == spec.packed_input_generation,
              "Q4.2 packed input generation is inconsistent");
      require(!direct_output || exact_direct_output,
              "Q4.2 direct output is not its exact affine row range");
      require((direct_input || (member_input.buffer.usage() &
                                vk::BufferUsageFlagBits::eTransferSrc)) &&
                  (direct_output || (member_output.buffer.usage() &
                                     vk::BufferUsageFlagBits::eTransferDst)),
              "Q4.2 physical batch transfer usage is invalid");
      copied_input_members += static_cast<std::size_t>(!direct_input);
      direct_input_members += static_cast<std::size_t>(direct_input);
      direct_output_members += static_cast<std::size_t>(direct_output);
      member_bindings.emplace_back(std::move(member_input),
                                   std::move(member_output));
      expected_row_begin = member.packed_row_end;
    }
    require(expected_row_begin == m,
            "Q4.2 physical batch does not cover active rows");
    require(!copied_input_members || (packed_input_buffer.usage() &
                                      vk::BufferUsageFlagBits::eTransferDst),
            "Q4.2 copied physical batch input is not transfer writable");
  }
  const auto useful_n = spec.n_end - spec.n_begin;
  const auto logical_input_bytes = checked_multiply(
      checked_multiply(m, k, "Q4.2 diagnostic input extent overflows"),
      spec.activation.input_element_bytes,
      "Q4.2 diagnostic input bytes overflow");
  const auto logical_output_bytes = checked_multiply(
      checked_multiply(m, useful_n, "Q4.2 diagnostic output extent overflows"),
      spec.activation.output_element_bytes,
      "Q4.2 diagnostic output bytes overflow");
  const auto logical_multiplications = checked_multiply(
      checked_multiply(m, k, "Q4.2 diagnostic multiplication extent overflows"),
      useful_n, "Q4.2 diagnostic multiplication count overflows");
  const auto logical_read_only_bytes = checked_add(
      checked_add(logical_weight_bytes, logical_scale_bytes,
                  "Q4.2 diagnostic packed bytes overflow"),
      spec.bias ? bias_bytes : 0, "Q4.2 diagnostic read bytes overflow");
  VulkanDeviceOperationDetail dispatch_detail{
      {m, k, useful_n, logical_input_bytes, logical_read_only_bytes,
       logical_output_bytes,
       checked_multiply(logical_multiplications, std::size_t{2},
                        "Q4.2 diagnostic arithmetic count overflows")},
      logical_multiplications,
      logical_multiplications,
      spec.diagnostic_weight_identity,
      spec.correlation.unit.unit_index,
      spec.diagnostic_semantic_role,
      spec.members.empty() ? 1 : spec.members.size()};
  dispatch_detail.activation_input_implementation =
      static_cast<std::uint8_t>(spec.activation.input);
  dispatch_detail.activation_output_implementation =
      static_cast<std::uint8_t>(spec.activation.output);
  dispatch_detail.computation_mode =
      static_cast<std::uint8_t>(spec.activation.computation_mode);
  dispatch_detail.tuning_probe = spec.tuning_probe ? 1 : 0;
  std::optional<VulkanRuntimeNeutralZeroBinding> neutral_bias;
  if (!spec.bias)
    neutral_bias.emplace(spec.runtime->acquire_neutral_zero_binding());
  std::vector<PhysicalAccessRange> physical_ranges;
  physical_ranges.reserve(checked_add(
      checked_add(kMaximumDescriptorCount,
                  checked_multiply(2, spec.members.size(),
                                   "Q4.2 physical access count overflows"),
                  "Q4.2 physical access count overflows"),
      (bridge_scratch ? 2 : 0) + (fused_silu_int16 ? 2 : 0),
      "Q4.2 physical access count overflows"));
  physical_ranges.push_back({PhysicalAccessDomain::VulkanBuffer,
                             weight.storage_identity(), weight_offset,
                             physical_weight_bytes, false});
  if (geometry.has_scale_payload)
    physical_ranges.push_back({PhysicalAccessDomain::VulkanBuffer,
                               scale.storage_identity(), scale_offset,
                               physical_scale_bytes, false});
  auto packed_input_access = physical_access(
      spec.input, input_bytes, copied_input_members != 0 || fused_silu_int16,
      "Q4.2 input physical range is invalid");
  packed_input_access.packed_input_generation = spec.packed_input_generation;
  packed_input_access.populates_packed_input = copied_input_members != 0;
  physical_ranges.push_back(packed_input_access);
  if (fused_silu_int16) {
    validate_tensor(spec.silu_int16_input_fusion->gate, input_bytes,
                    TensorDType::Float32, "fused SiLU gate input is invalid");
    validate_tensor(spec.silu_int16_input_fusion->up, input_bytes,
                    TensorDType::Float32, "fused SiLU up input is invalid");
    physical_ranges.push_back(
        physical_access(spec.silu_int16_input_fusion->gate, input_bytes, false,
                        "fused SiLU gate physical range is invalid"));
    physical_ranges.push_back(
        physical_access(spec.silu_int16_input_fusion->up, input_bytes, false,
                        "fused SiLU up physical range is invalid"));
  }
  if (spec.bias)
    physical_ranges.push_back(physical_access(
        *spec.bias, bias_bytes, false, "Q4.2 bias physical range is invalid"));
  else
    physical_ranges.push_back({PhysicalAccessDomain::VulkanBuffer,
                               neutral_bias->storage_identity, 0,
                               neutral_bias->size_bytes, false});
  const auto output_access = physical_access(
      spec.output, output_bytes, true, "Q4.2 output physical range is invalid");
  physical_ranges.push_back(output_access);
  if (spec.device_active_rows) {
    const auto count_offset = checked_add(
        spec.device_active_rows->counts.offset_bytes,
        checked_multiply(spec.device_active_rows->count_index,
                         sizeof(std::uint32_t),
                         "device-active packed GEMM count offset overflows"),
        "device-active packed GEMM count offset overflows");
    require(!overlaps(spec.device_active_rows->counts.buffer.storage_identity(),
                      count_offset, sizeof(std::uint32_t),
                      output_access.storage_identity, output_access.offset,
                      output_access.bytes),
            "device-active packed GEMM count overlaps output");
    physical_ranges.push_back(
        {PhysicalAccessDomain::VulkanBuffer,
         spec.device_active_rows->counts.buffer.storage_identity(),
         count_offset, sizeof(std::uint32_t), false});
  }
  if (bridge_scratch) {
    // H2D writes input scratch and compute/D2H uses output scratch. Neither
    // range may overlap another live reader/writer through an alternate
    // wrapper.
    physical_ranges.push_back(
        physical_access(spec.host_bridge_scratch->input, input_bytes, true,
                        "Q4.2 host bridge input physical range is invalid"));
    physical_ranges.push_back(
        physical_access(spec.host_bridge_scratch->output, output_bytes, true,
                        "Q4.2 host bridge output physical range is invalid"));
  }
  for (std::size_t index = 0; index < spec.members.size(); ++index) {
    const auto member_rows = spec.members[index].packed_row_end -
                             spec.members[index].packed_row_begin;
    if (spec.members[index].input_mode == QuantizedVulkanGemmMemberInput::Copy)
      physical_ranges.push_back(physical_access(
          spec.members[index].input,
          checked_multiply(checked_multiply(member_rows, k,
                                            "Q4.2 batch input range overflows"),
                           spec.activation.input_element_bytes,
                           "Q4.2 batch input range bytes overflow"),
          false, "Q4.2 batch input physical range is invalid"));
    if (spec.members[index].output_mode ==
        QuantizedVulkanGemmMemberOutput::Copy)
      physical_ranges.push_back(physical_access(
          spec.members[index].output,
          checked_multiply(
              checked_multiply(member_rows, n,
                               "Q4.2 batch output range overflows"),
              spec.activation.output_element_bytes,
              "Q4.2 batch output range bytes overflow"),
          true, "Q4.2 batch output physical range is invalid"));
  }

  if (argument_bank) {
    const PhysicalAccessRange bank_access{
        PhysicalAccessDomain::VulkanBuffer,
        argument_bank->buffer.storage_identity(), argument_bank->offset_bytes,
        argument_bank->size_bytes, true};
    for (const auto &range : physical_ranges)
      require(!conflicts(bank_access, range),
              "packed projection argument bank aliases an operand");
    physical_ranges.push_back(bank_access);
  }
  if (spec.invocation_argument_root) {
    const auto &root = *spec.invocation_argument_root;
    // The projection only reads a primary-published root. Its covering primary
    // orders packet replacement after prior compute reads and before its own
    // consumers; preparation performs no host write in that mode. Ordinary
    // host-published roots still require exclusive writable access.
    const PhysicalAccessRange root_access{
        PhysicalAccessDomain::VulkanBuffer, root.buffer.storage_identity(),
        root.offset_bytes, sizeof(VulkanBufferInvocationAddress),
        !spec.invocation_root_published_in_primary};
    for (const auto &range : physical_ranges)
      require(!conflicts(root_access, range),
              "packed projection argument root aliases an operand or bank");
    physical_ranges.push_back(root_access);
  }

  // Prepare all possible complete-M physical variants before admission. The
  // eventual converted-input choice must not allocate a conversion owner after
  // suspended logical requests have already published their capacity claims.
  std::shared_ptr<const DeferredVariantTable> deferred_table;
  if (spec.deferred_batch_role != QuantizedVulkanDeferredBatchRole::None) {
    require(
        spec.maximum_deferred_rows >= m && spec.maximum_deferred_rows <= 32 &&
            spec.deferred_batch_compatibility_identity &&
            spec.deferred_batch_operation_selection && spec.members.empty() &&
            !spec.input.storage()->is_host_storage() &&
            !spec.output.storage()->is_host_storage() &&
            (!spec.bias || !spec.bias->storage()->is_host_storage()),
        "Q4.2 deferred batch candidate must be device resident");
    if (spec.maximum_deferred_rows > 1)
      deferred_table = state_->prepare_deferred_variants(
          {spec.runtime, spec.source, variant.computation_mode,
           *spec.deferred_batch_operation_selection, spec.n_begin, spec.n_end,
           operation_descriptor_count, physical_weight_bytes,
           physical_scale_bytes, spec.bias ? bias_bytes : sizeof(float), 0,
           spec.activation, spec.converted_input_policy,
           spec.maximum_deferred_rows,
           spec.invocation_argument_root.has_value()},
          [&](std::size_t rows) {
            return select_tuned_variant(
                spec.runtime, spec.source, spec.resident_weight,
                variant.computation_mode, rows,
                *spec.deferred_batch_operation_selection, spec.activation,
                false, false, spec.converted_input_policy);
          });
  }
  const bool q8_resources =
      q8act1 || (deferred_table && deferred_table->has_converted_variant);
  auto q8_layout =
      q8_resources
          ? converted_input_scratch_layout(
                variant.accumulator_storage,
                deferred_table ? std::max(m, spec.maximum_deferred_rows) : m, k)
          : QuantizedVulkanInputScratchLayout{};
  if (deferred_table)
    q8_layout.bytes =
        std::max(q8_layout.bytes, deferred_table->maximum_converted_bytes);
  const auto q8_integer_partial_bytes =
      capture_consumer_integer_partials
          ? checked_multiply(
                checked_multiply(
                    checked_multiply(m, n,
                                     "KVR1.1 integer-partial rows overflow"),
                    checked_add(k / 32, static_cast<std::size_t>(k % 32 != 0),
                                "KVR1.1 integer-partial blocks overflow"),
                    "KVR1.1 integer-partial blocks overflow"),
                sizeof(std::int32_t), "KVR1.1 integer-partial bytes overflow")
          : std::size_t{0};
  const auto q8_scratch_bytes =
      q8_resources ? checked_add(q8_layout.bytes, q8_integer_partial_bytes,
                                 "KVR1.1 diagnostic scratch extent overflows")
                   : std::size_t{0};

  using TransientRole = QuantizedVulkanTransientDevicePlan::Role;
  const QuantizedVulkanTransientDevicePlan transient{
      spec.input.storage()->is_host_storage() && !bridge_scratch ? input_bytes
                                                                 : 0,
      q8_resources && ((!state_->shared_converted_input_scratch.is_valid() &&
                        !spec.ordered_composition_scratch.is_valid()) ||
                       capture_consumer_integer_partials)
          ? q8_scratch_bytes
          : 0,
      spec.bias && spec.bias->storage()->is_host_storage() ? bias_bytes : 0,
      spec.output.storage()->is_host_storage() && !bridge_scratch ? output_bytes
                                                                  : 0};

  using TransferRole = QuantizedVulkanHostTransferPlan::Role;
  const QuantizedVulkanHostTransferPlan transfer_plan{
      spec.input.storage()->is_host_storage() ? input_bytes : 0,
      spec.bias && spec.bias->storage()->is_host_storage() ? bias_bytes : 0,
      spec.output.storage()->is_host_storage() ? output_bytes : 0,
      preserve_host_output,
      bridge_scratch ? spec.host_bridge_scratch->input.memory_kind()
                     : TensorMemoryKind::GpuDeviceLocal,
      bridge_scratch && spec.host_bridge_scratch->input_staging.is_valid(),
      bridge_scratch ? spec.host_bridge_scratch->output.memory_kind()
                     : TensorMemoryKind::GpuDeviceLocal,
      bridge_scratch && spec.host_bridge_scratch->output_staging.is_valid()};

  QuantizedVulkanGemmLimits demand{1, 0,
                                   transfer_plan.transfer_count(),
                                   transient.payload_bytes()};

  const auto output_slot = state_->reserve(
      demand, std::move(physical_ranges), spec.ordered_composition_identity,
      spec.diagnostic_weight_identity, spec.diagnostic_semantic_role,
      spec.diagnostic_core_bank, spec.correlation);
  ReservationGuard reservation{state_, demand, output_slot};

  std::optional<ExecutionDiagnosticTimingScope> object_timing(
      std::in_place,
      ExecutionDiagnosticStage::VulkanPreparationObjectConstruction);
  const bool keep_physical =
      reusable && reads_arguments && !row_tile_child &&
      spec.deferred_batch_role == QuantizedVulkanDeferredBatchRole::None &&
      !spec.probe_interval && !spec.tuning_probe &&
      !capture_consumer_integer_partials && demand.transfers == 0 &&
      demand.transient_device_bytes == 0;
  std::unique_ptr<PreparedQuantizedVulkanGemm::Impl> prior;
  if (keep_physical && reusable->has_reusable_resources() &&
      reusable->impl_->owner == state_ &&
      reusable->impl_->runtime == spec.runtime)
    prior = std::move(reusable->impl_);
  auto impl = std::make_unique<PreparedQuantizedVulkanGemm::Impl>();
  impl->keep_physical_for_reuse = keep_physical;
  // Descriptor/pipeline reuse is independent of who covers GPU completion.
  // A covering owner needs no private command/fence; leave old private leases
  // with the settled prior object to retire, and acquire them normally when
  // the new invocation instead owns its standalone submission.
  if (prior && !spec.evaluation_owned_fence) {
    impl->command = std::move(prior->command);
    impl->fence = std::move(prior->fence);
    impl->command_encoded = prior->command_encoded;
  }
  // A command may be retained only while every recorded binding/dependency
  // stays equal. Changed current barriers re-record this same physical owner.
  const auto invalidate_encoding = [&] {
    if (impl->command_encoded) {
      auto access = impl->command.acquire_host_access();
      access.reset_command_buffer();
      impl->command_encoded = false;
    }
  };

  impl->owner = state_;
  impl->demand = demand;
  impl->output_slot = output_slot;
  impl->runtime = spec.runtime;
  impl->control = std::make_shared<QuantizedVulkanGemmCancellation::Control>();
  impl->completion_route = std::move(spec.completion_route);
  impl->test_control = spec.test_control;
  impl->operation_identity = spec.operation_identity;
  impl->source = spec.source;
  impl->resident_weight = spec.resident_weight;
  impl->variant = spec.variant;
  impl->q8_selected = q8act1;
  impl->ordered_composition_identity = spec.ordered_composition_identity;
  impl->ordered_composition_scratch_slot =
      spec.ordered_composition_scratch_slot;
  require(!spec.serial_converted_input ||
              (spec.ordered_composition_identity &&
               spec.ordered_composition_scratch.is_valid()),
          "serial converted input has no ordered scratch owner");
  impl->serial_converted_input = spec.serial_converted_input;
  impl->activation = spec.activation;
  impl->probe_interval = std::move(spec.probe_interval);
  if (spec.test_control &&
      (!spec.test_control->original_input_readback.empty() ||
       !spec.test_control->converted_input_readback.empty() ||
       capture_consumer_integer_partials)) {
    require(
        q8act1 && !row_tile_child &&
            (!spec.logical_rows || spec.logical_rows == m) &&
            spec.test_control->original_input_readback.size() == input_bytes &&
            spec.test_control->converted_input_readback.size() ==
                q8_layout.bytes &&
            (!capture_consumer_integer_partials ||
             (variant.physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
              spec.n_begin == 0 && spec.n_end == n &&
              !spec.deferred_batch_compatibility_identity &&
              spec.test_control->consumer_integer_partials_readback.size() ==
                  q8_integer_partial_bytes)),
        "Q8ACT diagnostic readback shape is invalid");
  }

  const auto acquire_staging = [&](std::size_t role, std::size_t bytes) {
    return packed_transfer_staging(spec.runtime, state_->initialized_transient,
                                   role, bytes);
  };

  DeviceBinding input;
  if (spec.input.storage()->is_host_storage()) {
    const auto device_handle =
        bridge_scratch
            ? std::move(spec.host_bridge_scratch->input)
            : full_activation_handle(
                  transient.allocate(spec.runtime, TransientRole::Input,
                                     state_->initialized_transient.get()),
                  input_bytes, input_dtype,
                  spec.activation.input_element_bytes);
    auto pooled_input_staging =
        (!bridge_scratch ||
         !spec.host_bridge_scratch->input_staging.is_valid()) &&
                PreparedVulkanTransfer::requires_private_staging(
                    device_handle.memory_kind(), false)
            ? acquire_staging(0, input_bytes)
            : std::nullopt;
    const auto *input_staging =
        pooled_input_staging ? &*pooled_input_staging
        : bridge_scratch && spec.host_bridge_scratch->input_staging.is_valid()
            ? &spec.host_bridge_scratch->input_staging
            : nullptr;
    impl->transfers[impl->pre_transfer_count++] =
        transfer_plan.prepare(TransferRole::Input, spec.input, device_handle,
                              spec.operation_identity, input_staging);
    input = bridge_scratch
                ? std::move(bridge_scratch->first)
                : bind_device(device_handle, input_bytes, spec.runtime,
                              input_dtype, "Q4.2 prepared input is invalid");
  } else {
    input = bind_device(spec.input, input_bytes, spec.runtime, input_dtype,
                        "Q4.2 device input is invalid");
  }
  if (fused_silu_int16) {
    impl->silu_gate = bind_device(
        spec.silu_int16_input_fusion->gate, input_bytes, spec.runtime,
        TensorDType::Float32, "fused SiLU gate binding is invalid");
    impl->silu_up =
        bind_device(spec.silu_int16_input_fusion->up, input_bytes, spec.runtime,
                    TensorDType::Float32, "fused SiLU up binding is invalid");
    impl->fused_conversion_sources = {impl->silu_gate, impl->silu_up};
  }
  if (q8_resources) {
    impl->q8_original_input = input;
    impl->q8_integer_partial_offset =
        capture_consumer_integer_partials ? q8_layout.bytes : 0;
    if (!transient.bytes(TransientRole::ConvertedInput) &&
        spec.ordered_composition_scratch.is_valid()) {
      // The graph's covering workspace lease owns these bytes through the
      // final consumer. Binding validates its actual type, runtime and extent.
      impl->q8_scratch = bind_device(
          spec.ordered_composition_scratch, q8_scratch_bytes, spec.runtime,
          TensorDType::UInt32, "ordered converted-input scratch is invalid");
    } else if (!transient.bytes(TransientRole::ConvertedInput)) {
      require(q8_scratch_bytes <=
                  state_->shared_converted_input_scratch_slot_bytes,
              "Q8ACT2 shared scratch slot is too small");
      impl->serial_converted_input = state_->serial_shared_conversion;
      const auto scratch_slot = impl->serial_converted_input
          ? std::size_t{0}
          : spec.ordered_composition_scratch_slot.value_or(output_slot);
      require(scratch_slot < state_->shared_converted_input_scratch_slots,
              "Q8ACT2 shared scratch slot exceeds its pool");
      const auto offset = checked_add(
          state_->shared_converted_input_scratch.offset_bytes(),
          checked_multiply(scratch_slot,
                           state_->shared_converted_input_scratch_slot_bytes,
                           "Q8ACT2 shared scratch slot overflows"),
          "Q8ACT2 shared scratch offset overflows");
      const auto scratch_words =
          checked::try_narrow<std::int64_t>(q8_scratch_bytes / 4);
      if (!scratch_words)
        throw std::overflow_error("Q8ACT2 scratch shape overflows");
      TensorHandle scratch(TensorDesc::u32({scratch_words.value()}),
                           state_->shared_converted_input_scratch.storage(),
                           offset, q8_scratch_bytes);
      impl->q8_scratch = bind_device(
          scratch, q8_scratch_bytes, spec.runtime, TensorDType::UInt32,
          "Q8ACT2 shared scratch binding is invalid");
    } else {
      auto scratch_storage =
          transient.allocate(spec.runtime, TransientRole::ConvertedInput,
                             state_->initialized_transient.get());
      const auto words = checked::try_narrow<std::int64_t>(
          q8_scratch_bytes / sizeof(std::uint32_t));
      if (!words)
        throw std::overflow_error("Q8ACT2 transient shape overflows");
      impl->q8_scratch = bind_device(
          TensorHandle(TensorDesc::u32({words.value()}), scratch_storage),
          q8_scratch_bytes, spec.runtime, TensorDType::UInt32,
          "Q8ACT2 transient binding is invalid");
    }
    if (q8act1)
      input = impl->q8_scratch;
  }

  DeviceBinding bias;
  bool has_bias = static_cast<bool>(spec.bias);
  if (!spec.bias) {
    if (!neutral_bias->buffer || neutral_bias->storage_identity == 0 ||
        neutral_bias->size_bytes != sizeof(float))
      throw std::logic_error("Q4.2 neutral-zero binding is invalid");
    bias = {nullptr,
            {},
            neutral_bias->buffer,
            neutral_bias->storage_identity,
            0,
            sizeof(float)};
  } else if (spec.bias->storage()->is_host_storage()) {
    auto device = transient.allocate(spec.runtime, TransientRole::Bias,
                                     state_->initialized_transient.get());
    auto device_handle = full_activation_handle(
        device, bias_bytes, TensorDType::Float32, sizeof(float));
    auto pooled_bias_staging = acquire_staging(1, bias_bytes);
    impl->transfers[impl->pre_transfer_count++] = transfer_plan.prepare(
        TransferRole::Bias, *spec.bias, device_handle, spec.operation_identity,
        pooled_bias_staging ? &*pooled_bias_staging : nullptr);
    bias = bind_device(device_handle, bias_bytes, spec.runtime,
                       TensorDType::Float32, "Q4.2 prepared bias is invalid");
  } else {
    bias = bind_device(*spec.bias, bias_bytes, spec.runtime,
                       TensorDType::Float32, "Q4.2 device bias is invalid");
  }

  DeviceBinding output;
  if (spec.output.storage()->is_host_storage()) {
    auto device_handle =
        bridge_scratch
            ? std::move(spec.host_bridge_scratch->output)
            : full_activation_handle(
                  transient.allocate(spec.runtime, TransientRole::Output,
                                     state_->initialized_transient.get()),
                  output_bytes, output_dtype,
                  spec.activation.output_element_bytes);
    output = bridge_scratch
                 ? std::move(bridge_scratch->second)
                 : bind_device(device_handle, output_bytes, spec.runtime,
                               output_dtype, "Q4.2 prepared output is invalid");
    auto pooled_output_staging =
        (!bridge_scratch ||
         !spec.host_bridge_scratch->output_staging.is_valid()) &&
                PreparedVulkanTransfer::requires_private_staging(
                    device_handle.memory_kind(), false)
            ? acquire_staging(2, output_bytes)
            : std::nullopt;
    const auto *output_staging =
        pooled_output_staging ? &*pooled_output_staging
        : bridge_scratch && spec.host_bridge_scratch->output_staging.is_valid()
            ? &spec.host_bridge_scratch->output_staging
            : nullptr;
    if (transfer_plan.bytes(TransferRole::OutputInitialization))
      impl->transfers[impl->pre_transfer_count++] = transfer_plan.prepare(
          TransferRole::OutputInitialization, spec.output, device_handle,
          spec.operation_identity, output_staging);
    impl->output_transfer = true;
    impl->transfers[impl->pre_transfer_count] =
        transfer_plan.prepare(TransferRole::Output, device_handle, spec.output,
                              spec.operation_identity, output_staging);
  } else {
    output = bind_device(spec.output, output_bytes, spec.runtime, output_dtype,
                         "Q4.2 device output is invalid");
  }

  std::optional<DeviceUint32RangeBinding> device_active_row_binding;
  if (spec.device_active_rows) {
    device_active_row_binding = bind_device_uint32_range(
        spec.device_active_rows->counts, spec.device_active_rows->count_index,
        spec.runtime);
    impl->device_active_row_counts = device_active_row_binding->device;
    impl->device_active_row_counts.storage =
        spec.device_active_rows->counts.retained_storage;
    impl->device_active_row_push = std::array{
        device_active_row_binding->element_offset,
        checked_u32(device_row_begin,
                    "device-active packed GEMM row begin exceeds shader"),
        checked_u32(device_row_capacity,
                    "device-active packed GEMM row capacity exceeds shader"),
        checked_u32(m,
                    "device-active packed GEMM tile capacity exceeds shader")};
  }

  impl->logical_input = q8_resources ? impl->q8_original_input : input;
  impl->compute_input = input;
  const auto host_transfers = impl->pre_transfer_count + impl->output_transfer;
  impl->composed_host_transfers =
      host_transfers != 0 &&
      std::all_of(impl->transfers.begin(),
                  impl->transfers.begin() + host_transfers,
                  [](const auto &transfer) { return transfer.uses_staging(); });
  if (!impl->composed_host_transfers && impl->pre_transfer_count > 1)
    impl->transfer_command_scratch.reserve(impl->pre_transfer_count);
  impl->logical_bias = bias;
  impl->logical_output = output;
  impl->evaluation_owned_fence = spec.evaluation_owned_fence;
  impl->logical_rows = m;
  impl->logical_k = k;
  impl->logical_n = n;
  impl->input_row_stride = spec.input_row_stride_elements;
  impl->output_row_stride = spec.output_row_stride_elements;
  impl->n_begin = spec.n_begin;
  impl->n_end = spec.n_end;
  impl->has_bias = has_bias;
  impl->deferred_batch_role = spec.deferred_batch_role;
  impl->deferred_batch_compatibility_identity =
      spec.deferred_batch_compatibility_identity;
  impl->input_descriptor = descriptors.input;
  impl->vector_input_descriptor = descriptors.vector_input;
  impl->output_descriptor = descriptors.output;

  if (!spec.members.empty()) {
    impl->member_bindings = std::move(member_bindings);
    impl->pre_copies.reserve(spec.members.size());
    impl->post_copies.reserve(spec.members.size());
    for (std::size_t index = 0; index < spec.members.size(); ++index) {
      const auto &member = spec.members[index];
      const auto &member_input = impl->member_bindings[index].first;
      const auto &member_output = impl->member_bindings[index].second;
      const auto member_rows = member.packed_row_end - member.packed_row_begin;
      const auto member_input_bytes = checked_multiply(
          checked_multiply(member_rows, k,
                           "Q4.2 batch input copy extent overflows"),
          spec.activation.input_element_bytes,
          "Q4.2 batch input copy bytes overflow");
      const auto member_output_bytes = checked_multiply(
          checked_multiply(member_rows, n,
                           "Q4.2 batch output copy extent overflows"),
          spec.activation.output_element_bytes,
          "Q4.2 batch output copy bytes overflow");
      const auto &physical_input =
          q8_resources ? impl->q8_original_input : input;
      const auto packed_input_offset = checked_add(
          physical_input.offset,
          checked_multiply(
              checked_multiply(member.packed_row_begin, k,
                               "Q4.2 packed input row offset overflows"),
              spec.activation.input_element_bytes,
              "Q4.2 packed input byte offset overflows"),
          "Q4.2 packed input binding offset overflows");
      const auto packed_output_offset = checked_add(
          output.offset,
          checked_multiply(
              checked_multiply(member.packed_row_begin, n,
                               "Q4.2 packed output row offset overflows"),
              spec.activation.output_element_bytes,
              "Q4.2 packed output byte offset overflows"),
          "Q4.2 packed output binding offset overflows");
      if (member.input_mode == QuantizedVulkanGemmMemberInput::Copy)
        impl->pre_copies.push_back(
            {member_input.buffer.buffer(),
             physical_input.buffer.buffer(),
             {member_input.offset, packed_input_offset, member_input_bytes},
             member_input.storage_identity,
             physical_input.storage_identity});
      if (member.output_mode == QuantizedVulkanGemmMemberOutput::Copy)
        impl->post_copies.push_back(
            {output.buffer.buffer(),
             member_output.buffer.buffer(),
             {packed_output_offset, member_output.offset, member_output_bytes},
             output.storage_identity,
             member_output.storage_identity});
    }
  }
  object_timing.reset();

  const auto blocks_per_row =
      k / geometry.block_values +
      static_cast<std::size_t>(k % geometry.block_values != 0);
  const auto weight_row_bytes = checked_multiply(
      blocks_per_row, geometry.block_bytes, "Q4.2 weight row extent overflow");
  require(logical_weight_bytes ==
              (palette_layout
                   ? spec.source.logical_payload_bytes(0)
                   : checked_multiply(n, weight_row_bytes,
                                      "Q4.2 logical weight extent overflow")),
          "Q4.2 resident logical weight extent is inconsistent");
  if (palette_layout)
    require(weight_row_bytes == palette_layout->index_row_stride_bytes &&
                !device_active_rows && !q8act1 && !direct_int16_input &&
                !int16_block32,
            "common palette Vulkan layout or execution mode is invalid");
  const auto scale_row_bytes = geometry.has_scale_payload ? blocks_per_row : 0;
  if (geometry.has_scale_payload)
    require(
        logical_scale_bytes ==
            checked_multiply(n, scale_row_bytes,
                             "quantized Vulkan logical scale extent overflow"),
        "quantized Vulkan resident logical scale extent is inconsistent");

  // These are BDA invocation addresses, not VkDescriptorBufferInfo offsets.
  // The common InvocationWords ABI requires word alignment; a selected kernel
  // may strengthen it. Device descriptor-offset limits do not constrain rows.
  constexpr std::size_t kInvocationWordAlignmentBytes = alignof(std::uint32_t);
  const auto *selection = spec.variant.kernel_selection();
  const auto alignment = selection
      ? selection->requirement().required_descriptor_alignment_bytes
      : kInvocationWordAlignmentBytes;
  require(weight_offset % alignment == 0 &&
              (!geometry.has_scale_payload || scale_offset % alignment == 0) &&
              input.offset % alignment == 0 && bias.offset % alignment == 0 &&
              output.offset % alignment == 0,
          "quantized GEMM operand addresses violate selected shader alignment");
  require(!q8_resources ||
              impl->q8_original_input.offset % kInvocationWordAlignmentBytes == 0,
          "converted-input source address violates shader word alignment");
  const auto max_range =
      spec.runtime->capability_snapshot().single_storage_buffer_limit();
  require(
      physical_weight_bytes <= max_range &&
          (!geometry.has_scale_payload || physical_scale_bytes <= max_range) &&
          input.bytes <= max_range && bias.bytes <= max_range &&
          output.bytes <= max_range &&
          (!device_active_row_binding ||
           device_active_row_binding->device.bytes <= max_range) &&
          (!q8_resources || impl->q8_original_input.bytes <= max_range) &&
          (!q8_resources || impl->q8_scratch.bytes <= max_range),
      "Q4.2 descriptor range exceeds the selected device");

  const auto requirements = make_quantized_vulkan_device_requirements(
      *spec.runtime, spec.variant, spec.n_begin, spec.n_end,
      operation_descriptor_count,
      std::max({physical_weight_bytes, physical_scale_bytes, input.bytes,
                bias.bytes, output.bytes,
                device_active_row_binding
                    ? device_active_row_binding->device.bytes
                    : 0,
                q8_resources ? impl->q8_original_input.bytes : 0,
                q8_resources ? impl->q8_scratch.bytes : 0}),
      checked_add(
          checked_add(
              checked_add(physical_weight_bytes, physical_scale_bytes,
                          "quantized Vulkan resident device extent overflow"),
              demand.transient_device_bytes,
              "Q4.2 device capacity extent overflow"),
          q8_resources && state_->shared_converted_input_scratch.is_valid() &&
                  !capture_consumer_integer_partials
              ? q8_scratch_bytes
              : 0,
          "Q8ACT2 device capacity extent overflow"),
      0);
  auto dispatch_geometry =
      validate_quantized_vulkan_minimum_profile(*spec.runtime, requirements);
  if (device_active_rows) {
    const auto &capability = spec.runtime->capability_snapshot();
    const auto groups = checked_add(
        useful_n / 128, static_cast<std::size_t>(useful_n % 128 != 0),
        "device-active packed GEMM group count overflows");
    require(capability.max_workgroup_invocations >= 128 &&
                capability.max_workgroup_size_x >= 128 && groups != 0 &&
                groups <= capability.max_workgroup_count_x,
            "device-active packed GEMM dispatch exceeds device limits");
    dispatch_geometry = {
        128,
        1,
        1,
        checked_u32(groups,
                    "device-active packed GEMM group count exceeds Vulkan"),
        1,
        1};
  }
  PushConstants push{
      checked_u32(m, "Q4.2 M exceeds push constants"),
      checked_u32(k, "Q4.2 K exceeds push constants"),
      checked_u32(n, "Q4.2 N exceeds push constants"),
      checked_u32(spec.n_begin, "Q4.2 n_begin exceeds push constants"),
      checked_u32(spec.n_end, "Q4.2 n_end exceeds push constants"),
      checked_u32(q8act1 ? q8_layout.row_stride_words
                         : spec.input_row_stride_elements,
                  "Q4.2 input stride exceeds push constants"),
      checked_u32(weight_row_bytes,
                  "Q4.2 weight stride exceeds push constants"),
      checked_u32(spec.output_row_stride_elements,
                  "Q4.2 output stride exceeds push constants"),
      has_bias ? 1u : 0u,
      checked_u32(logical_weight_bytes,
                  "Q4.2 logical weight exceeds push constants"),
      checked_u32(palette_layout ? palette_layout->group_width
                                 : scale_row_bytes,
                  "quantized Vulkan scale/palette width exceeds push constants"),
      checked_u32(
          palette_layout ? palette_layout->metadata_offset_bytes
                         : logical_scale_bytes,
          "quantized Vulkan logical scale extent exceeds push constants")};
  if (palette_layout)
    impl->palette_push = std::array{
        checked_u32(palette_layout->palette_offset_bytes,
                    "common palette Vulkan offset exceeds push constants"),
        checked_u32(palette_layout->first_row,
                    "common palette Vulkan first row exceeds push constants")};

  impl->retained_storage[descriptors.input] = input.storage;
  if (descriptors.vector_input)
    impl->retained_storage[*descriptors.vector_input] = input.storage;
  impl->retained_storage[descriptors.bias] = bias.storage;
  impl->retained_storage[descriptors.output] = output.storage;
  impl->retained_buffers[descriptors.blocks] = weight;
  if (descriptors.scales)
    impl->retained_buffers[*descriptors.scales] = scale;
  impl->retained_buffers[descriptors.input] = input.buffer;
  if (descriptors.vector_input)
    impl->retained_buffers[*descriptors.vector_input] = input.buffer;
  impl->retained_buffers[descriptors.bias] = bias.buffer;
  impl->retained_buffers[descriptors.output] = output.buffer;

  impl->descriptor_storage_identities[descriptors.blocks] =
      weight.storage_identity();
  if (descriptors.scales)
    impl->descriptor_storage_identities[*descriptors.scales] =
        scale.storage_identity();
  impl->descriptor_storage_identities[descriptors.input] =
      input.storage_identity;
  if (descriptors.vector_input)
    impl->descriptor_storage_identities[*descriptors.vector_input] =
        input.storage_identity;
  impl->descriptor_storage_identities[descriptors.bias] = bias.storage_identity;
  impl->descriptor_storage_identities[descriptors.output] =
      output.storage_identity;
  if (device_active_row_binding) {
    const auto descriptor = descriptors.count;
    impl->retained_buffers[descriptor] =
        device_active_row_binding->device.buffer;

    impl->descriptor_storage_identities[descriptor] =
        device_active_row_binding->device.storage_identity;
  }
  impl->descriptor_offsets[descriptors.blocks] = weight_offset;
  impl->descriptor_bytes[descriptors.blocks] = physical_weight_bytes;
  if (descriptors.scales) {
    impl->descriptor_offsets[*descriptors.scales] = scale_offset;
    impl->descriptor_bytes[*descriptors.scales] = physical_scale_bytes;
  }
  impl->descriptor_offsets[descriptors.input] = input.offset;
  impl->descriptor_bytes[descriptors.input] = input.bytes;
  if (descriptors.vector_input) {
    impl->descriptor_offsets[*descriptors.vector_input] = input.offset;
    impl->descriptor_bytes[*descriptors.vector_input] = input.bytes;
  }
  impl->descriptor_offsets[descriptors.bias] = bias.offset;
  impl->descriptor_bytes[descriptors.bias] = bias.bytes;
  impl->descriptor_offsets[descriptors.output] = output.offset;
  impl->descriptor_bytes[descriptors.output] = output.bytes;
  if (device_active_row_binding) {
    impl->descriptor_offsets[descriptors.count] =
        device_active_row_binding->device.offset;
    impl->descriptor_bytes[descriptors.count] =
        device_active_row_binding->device.bytes;
  }


  {
    const auto device_address = [](const VulkanBufferSlice &slice) {
      return slice.buffer.device_address() + slice.offset_bytes;
    };
    const auto current_slice = [&](const DeviceBinding &binding) {
      return VulkanBufferSlice{spec.runtime->place(), binding.buffer,
                               binding.offset, binding.bytes};
    };
    const auto weight_address = device_address(
        {spec.runtime->place(), weight, weight_offset, physical_weight_bytes});
    const auto bias_address = has_bias
        ? device_address(current_slice(bias))
        : neutral_bias->device_address;
    const auto scale_address = geometry.has_scale_payload
        ? device_address(
              {spec.runtime->place(), scale, scale_offset, physical_scale_bytes})
        : vk::DeviceAddress{0};
    const std::array addresses{
        device_address(
            current_slice(input)),
        device_address(
            current_slice(output)),
        fused_silu_int16
            ? device_address(current_slice(impl->silu_gate))
        : q8act1
            ? device_address(
                  current_slice(impl->q8_original_input))
        : device_active_row_binding
            ? device_address(
                  {spec.runtime->place(),
                   spec.device_active_rows->counts.buffer,
                   checked_add(spec.device_active_rows->counts.offset_bytes,
                               checked_multiply(
                                   spec.device_active_rows->count_index,
                                   sizeof(std::uint32_t),
                                   "fixed device-active count offset overflows"),
                               "fixed device-active count offset overflows"),
                   sizeof(std::uint32_t)})
            : vk::DeviceAddress{0},
        fused_silu_int16
            ? device_address(current_slice(impl->silu_up))
            : vk::DeviceAddress{0},
        fused_silu_int16
            ? device_address(
                  current_slice(impl->q8_original_input))
            : vk::DeviceAddress{0},
        weight_address, bias_address, scale_address};
    const auto published_addresses = std::span(addresses).first(palette_layout ? 7 : 8);
    std::memcpy(argument_bank->buffer.persistent_mapped_data() + argument_bank->offset_bytes,
                published_addresses.data(), published_addresses.size_bytes());
    if (palette_layout) {
      // Palette weights have no separate scale pointer. Reuse its two words
      // for the current palette origin and selected weight row, preserving
      // the frame's existing 64-byte bound.
      std::memcpy(argument_bank->buffer.persistent_mapped_data() +
                      argument_bank->offset_bytes +
                      7 * sizeof(vk::DeviceAddress),
                  impl->palette_push->data(), sizeof(*impl->palette_push));
      *impl->palette_push = {0, 0};
    }
    if (device_active_row_binding)
      (*impl->device_active_row_push)[0] = 0;
    impl->invocation_arguments = argument_bank;
    impl->retained_buffers[native_descriptor_count] = argument_bank->buffer;
    impl->descriptor_storage_identities[native_descriptor_count] =
        argument_bank->buffer.storage_identity();
    impl->descriptor_offsets[native_descriptor_count] =
        argument_bank->offset_bytes;
    impl->descriptor_bytes[native_descriptor_count] =
        argument_bank->size_bytes;
    impl->fixed_projection_push = FixedProjectionPushConstants{
        push,
        device_address(*argument_bank),
        vk::DeviceAddress{0},
        vk::DeviceAddress{0},
        vk::DeviceAddress{0}};
    if (spec.invocation_argument_root) {
      // The covering execution owner supplies an exclusive stable root. Its
      // current bank remains an invocation pin; neither pointer publication
      // nor the additional shader load changes arithmetic or queue ownership.
      const auto &root = *spec.invocation_argument_root;
      const std::array bank_address{
          impl->fixed_projection_push->argument_address};
      if (spec.invocation_root_published_in_primary)
        impl->primary_invocation_frame = bank_address.front();
      else
        std::memcpy(root.buffer.persistent_mapped_data() + root.offset_bytes,
                    bank_address.data(), sizeof(bank_address));
      impl->invocation_argument_root = root;
      impl->fixed_projection_push->argument_address =
          device_address(root);
    }
    impl->fixed_projection_push_bytes =
        sizeof(PushConstants) +
        (geometry.has_scale_payload || palette_layout ? 4U : 3U) *
            sizeof(vk::DeviceAddress);
  }

  auto words =
      device_active_rows
          ? device_active_row_shader_words(variant.physical_format,
                                           spec.activation, descriptors.count)
      : capture_consumer_integer_partials
          ? integer_partial_diagnostic_shader_words(variant, spec.activation)
          : select_quantized_vulkan_shader_module(variant, spec.activation);
  if (!is_packed_prefill_matrix_kernel(selected_kernel))
    words = packed_projection_fixed_words(words, native_descriptor_count);
  std::optional<ExecutionDiagnosticTimingScope> resource_timing(
      std::in_place,
      ExecutionDiagnosticStage::VulkanPreparationResourceAcquisition);
  const auto push_bytes = impl->fixed_projection_push_bytes +
      (device_active_row_binding ? sizeof(*impl->device_active_row_push) : 0);
  const auto pipeline_variant =
      variant.compiled_active_rows |
      kProjectionFixedVariant |
      (capture_consumer_integer_partials ? std::uint32_t{1} << 31U : 0U);
  {
    const std::array specialization{
        VulkanComputeSpecializationConstant(
            11, 1u),
        VulkanComputeSpecializationConstant(
            12, static_cast<std::uint32_t>(
                    spec.invocation_argument_root.has_value()))};
    impl->pipeline = spec.runtime->acquire_compute_pipeline(
        vulkan_kernel_identity(selected_kernel),
        activation_pipeline_variant(spec.activation), words, 0, push_bytes,
        pipeline_variant, specialization);
  }
  if (q8_resources) {

    const auto conversion_plan = plan_converted_input(
        *spec.runtime, m, k, spec.input_row_stride_elements, q8_layout,
        fused_silu_int16);
    impl->q8_conversion_push = conversion_plan.push;
    impl->q8_fixed_conversion_push = FixedConversionPushConstants{
        impl->q8_conversion_push, impl->fixed_projection_push->argument_address};
    if (fused_silu_int16) {
      // Composition consumes the converted bank directly. Supplying the real
      // specialization (not just a cache discriminator) omits the incidental
      // product store while preserving the converter's arithmetic and bytes.
      const auto materialize =
          spec.ordered_composition_identity == 0 ? 1U : 0U;
      {
        const std::array specialization{
            VulkanComputeSpecializationConstant(0, materialize),
            VulkanComputeSpecializationConstant(
                12, static_cast<std::uint32_t>(
                        spec.invocation_argument_root.has_value()))};
        impl->q8_conversion_pipeline = spec.runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(
                VulkanKernelId::QuantizedInt16SiluInputConversion),
            activation_pipeline_variant(spec.activation),
            kSiluInt16InputConvertFixedSpv, 0,
            sizeof(FixedConversionPushConstants),
            materialize | kProjectionFixedVariant, specialization);
      }
    } else if (q8act1) {
      const auto storage_index =
          static_cast<std::size_t>(spec.activation.input);
      auto conversion_words = converted_input_shader_words(
          variant.accumulator_storage, storage_index);

      {
        const std::array specialization{
            VulkanComputeSpecializationConstant(
                12, static_cast<std::uint32_t>(
                        spec.invocation_argument_root.has_value()))};
        impl->q8_conversion_pipeline = spec.runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(
                converted_input_kernel_id(variant.accumulator_storage)),
            activation_pipeline_variant(spec.activation), conversion_words, 0,
            sizeof(FixedConversionPushConstants), kProjectionFixedVariant,
            specialization);
      }
    } else {
      require(deferred_table && deferred_table->first_conversion_pipeline,
              "deferred converted input has no prepared converter");
      impl->q8_conversion_pipeline = deferred_table->first_conversion_pipeline;
    }

    (void)checked_u32(q8_layout.bytes,
                      "Q8ACT1 scratch extent exceeds shader address");
  }
  if (spec.deferred_batch_role != QuantizedVulkanDeferredBatchRole::None) {
    require(spec.deferred_batch_compatibility_identity &&
                spec.deferred_batch_operation_selection &&
                spec.members.empty() &&
                !spec.input.storage()->is_host_storage() &&
                !spec.output.storage()->is_host_storage(),
            "Q4.2 deferred batch candidate must be device resident");
    const auto &deferred = *spec.deferred_batch_operation_selection;
    require(
        deferred.input_row_stride_elements == k &&
            deferred.output_row_stride_elements == n &&
            deferred.n_begin == spec.n_begin && deferred.n_end == spec.n_end &&
            deferred.weight_descriptor_alignment_bytes <=
                quantized_vulkan_descriptor_offset_alignment(weight_offset) &&
            deferred.scale_descriptor_alignment_bytes <=
                quantized_vulkan_descriptor_offset_alignment(scale_offset) &&
            deferred.bias_descriptor_alignment_bytes <=
                quantized_vulkan_descriptor_offset_alignment(bias.offset) &&
            deferred.has_bias == has_bias,
        "Q4.2 deferred batch operation selection is inconsistent");
  } else {
    require(!spec.deferred_batch_compatibility_identity &&
                !spec.deferred_batch_operation_selection,
            "Q4.2 direct operation has a deferred compatibility identity");
  }
  impl->batch_table = std::move(deferred_table);


  if (!row_tile_child) {
    if (!spec.evaluation_owned_fence && !impl->command)
      impl->command = spec.runtime->acquire_command_buffer();
    if (!spec.evaluation_owned_fence && !impl->fence)
      impl->fence = spec.runtime->acquire_fence();
  }
  auto correlation = spec.correlation;
  if (correlation.command_generation == 0)
    correlation.command_generation = spec.runtime->next_command_generation();
  correlation.operation_identity = spec.operation_identity;
  correlation.packed_rows = m;
  correlation.logical_range_begin = spec.n_begin;
  correlation.logical_range_end = spec.n_end;
  dispatch_detail.producer_to_gather_barriers =
      (impl->combined_member_count > 1 || !impl->pre_copies.empty()) ? 1 : 0;
  dispatch_detail.producer_to_compute_barriers = 1;
  dispatch_detail.compute_to_transfer_barriers =
      (impl->combined_member_count > 1 || !impl->post_copies.empty() ||
       !impl->evaluation_owned_fence)
          ? 1
          : 0;
  const auto copy_detail = [&](const auto &copies, bool output) {
    auto detail = dispatch_detail;
    detail.logical_multiplications = 0;
    detail.logical_accumulation_additions = 0;
    detail.producer_to_gather_barriers = 0;
    detail.producer_to_compute_barriers = 0;
    detail.compute_to_transfer_barriers = 0;
    detail.activation_input_implementation = 255;
    detail.activation_output_implementation = 255;
    detail.computation_mode = 255;
    detail.tuning_decision = 0;
    detail.tuning_candidate_count = 0;
    detail.tuning_probe = 0;
    detail.copy_regions = copies.size();
    detail.transfer_bytes = 0;
    for (const auto &copy : copies) {
      detail.transfer_bytes = checked_add(
          detail.transfer_bytes, static_cast<std::size_t>(copy.region.size),
          "Q4.2 diagnostic copy bytes overflow");
      detail.transfer_range_fingerprint = vulkan_transfer_range_fingerprint(
          detail.transfer_range_fingerprint, copy.source_storage_identity,
          copy.region.srcOffset, copy.destination_storage_identity,
          copy.region.dstOffset, copy.region.size);
    }
    if (!copies.empty()) {
      detail.first_source_storage_identity =
          copies.front().source_storage_identity;
      detail.first_source_offset_bytes = copies.front().region.srcOffset;
      detail.first_destination_storage_identity =
          copies.front().destination_storage_identity;
      detail.first_destination_offset_bytes = copies.front().region.dstOffset;
    }
    detail.workload = {};
    detail.workload.rows = m;
    if (output)
      detail.workload.output_bytes = detail.transfer_bytes;
    else
      detail.workload.input_bytes = detail.transfer_bytes;
    return detail;
  };
  if (!impl->pre_copies.empty() &&
      prepare_vulkan_copy_timing(
          spec.runtime,
          {VulkanDeviceOperationKind::DeviceToDeviceCopy,
           vulkan_packed_member_copy_operation_id(
               static_cast<std::uint32_t>(selected_kernel), false),
           1},
          correlation.command_generation, impl->pre_copy_timing,
          copy_detail(impl->pre_copies, false)) !=
          VulkanDispatchPrepareStatus::Prepared)
    throw std::length_error(
        "Q4.2 packed input copy timestamp capacity is occupied");
  if (prepare_vulkan_dispatch(
          spec.runtime, vulkan_kernel_identity(selected_kernel),
          {dispatch_geometry.group_count_x, dispatch_geometry.group_count_y,
           dispatch_geometry.group_count_z},
          correlation, impl->dispatch, {},
          dispatch_detail) != VulkanDispatchPrepareStatus::Prepared)
    throw std::length_error("Q4.2 timestamp query capacity is occupied");
  if (impl->test_control && impl->test_control->after_main_dispatch_prepared)
    impl->test_control->after_main_dispatch_prepared(
        impl->test_control->context);
  if (spec.deferred_batch_role != QuantizedVulkanDeferredBatchRole::None &&
      (prepare_vulkan_copy_timing(
           spec.runtime,
           {VulkanDeviceOperationKind::DeviceToDeviceCopy,
            vulkan_packed_member_copy_operation_id(
                static_cast<std::uint32_t>(selected_kernel), false),
            1},
           correlation.command_generation, impl->deferred_batch_pre_copy_timing,
           {dispatch_detail.workload, 0, 0, dispatch_detail.resource_identity,
            dispatch_detail.execution_unit, dispatch_detail.semantic_role,
            dispatch_detail.cohort_members}) !=
           VulkanDispatchPrepareStatus::Prepared ||
       prepare_vulkan_copy_timing(
           spec.runtime,
           {VulkanDeviceOperationKind::DeviceToDeviceCopy,
            vulkan_packed_member_copy_operation_id(
                static_cast<std::uint32_t>(selected_kernel), true),
            1},
           correlation.command_generation,
           impl->deferred_batch_post_copy_timing,
           {dispatch_detail.workload, 0, 0, dispatch_detail.resource_identity,
            dispatch_detail.execution_unit, dispatch_detail.semantic_role,
            dispatch_detail.cohort_members}) !=
           VulkanDispatchPrepareStatus::Prepared))
    throw std::length_error(
        "Q4.2 deferred batch timestamp capacity is occupied");
  if (!impl->post_copies.empty() &&
      prepare_vulkan_copy_timing(
          spec.runtime,
          {VulkanDeviceOperationKind::DeviceToDeviceCopy,
           vulkan_packed_member_copy_operation_id(
               static_cast<std::uint32_t>(selected_kernel), true),
           1},
          correlation.command_generation, impl->post_copy_timing,
          copy_detail(impl->post_copies, true)) !=
          VulkanDispatchPrepareStatus::Prepared)
    throw std::length_error(
        "Q4.2 packed output copy timestamp capacity is occupied");
  resource_timing.reset();
  impl->push = push;
  if (prior) {
    const auto same_range = [](const DeviceBinding &a, const DeviceBinding &b) {
      return a.buffer.storage_identity() == b.buffer.storage_identity() &&
             a.offset == b.offset && a.bytes == b.bytes;
    };
    // Copy-free scalar arguments address these views through the current
    // BDA frame. The recorded global compute dependency covers their producers;
    // member copies and fused sources still record exact physical regions.
    const bool current_copy_free_views =
        impl->invocation_arguments && impl->combined_member_count == 1 &&
        impl->pre_copies.empty() && impl->post_copies.empty() &&
        !impl->observation.fused_silu_int16_input;
    const auto same_bank = [](const auto &a, const auto &b) {
      return bool(a) == bool(b) && (!a || (a->buffer.storage_identity() ==
                                               b->buffer.storage_identity() &&
                                           a->offset_bytes == b->offset_bytes &&
                                           a->size_bytes == b->size_bytes));
    };
    if (prior->pipeline != impl->pipeline ||
        bool(prior->fixed_projection_push) !=
            bool(impl->fixed_projection_push) ||
        (impl->fixed_projection_push &&
         std::memcmp(&*prior->fixed_projection_push,
                     &*impl->fixed_projection_push,
                     sizeof(FixedProjectionPushConstants)) != 0) ||
        std::memcmp(&prior->push, &impl->push, sizeof(push)) != 0 ||
        prior->palette_push != impl->palette_push ||
        prior->pre_copies != impl->pre_copies ||
        prior->post_copies != impl->post_copies ||
        prior->device_active_row_push != impl->device_active_row_push ||
        (!current_copy_free_views &&
         !same_range(prior->device_active_row_counts,
                     impl->device_active_row_counts)) ||
        prior->q8_selected != impl->q8_selected ||
        prior->serial_converted_input != impl->serial_converted_input ||
        prior->q8_conversion_push != impl->q8_conversion_push ||
        (impl->fixed_projection_push && !current_copy_free_views &&
         (prior->compute_input.buffer.storage_identity() !=
              impl->compute_input.buffer.storage_identity() ||
          prior->logical_output.buffer.storage_identity() !=
              impl->logical_output.buffer.storage_identity())) ||
        (!current_copy_free_views &&
         (!same_range(prior->compute_input, impl->compute_input) ||
          !same_range(prior->logical_input, impl->logical_input) ||
          !same_range(prior->q8_original_input, impl->q8_original_input) ||
          !same_range(prior->q8_scratch, impl->q8_scratch))) ||
        !same_range(prior->silu_gate, impl->silu_gate) ||
        !same_range(prior->silu_up, impl->silu_up) ||
        prior->primary_invocation_frame != impl->primary_invocation_frame ||
        !same_bank(prior->invocation_argument_root,
                   impl->invocation_argument_root) ||
        (!impl->invocation_argument_root &&
         !same_bank(prior->invocation_arguments, impl->invocation_arguments)))
      invalidate_encoding();
  }
  try {
    if (q8_resources) {
      const auto conversion_plan = plan_converted_input(
          *spec.runtime, m, k, spec.input_row_stride_elements, q8_layout,
          fused_silu_int16);
      auto conversion_detail = dispatch_detail;
      conversion_detail.workload.output_bytes = q8_layout.bytes;
      conversion_detail.logical_multiplications = 0;
      conversion_detail.logical_accumulation_additions = 0;
      conversion_detail.producer_to_compute_barriers = 1;
      conversion_detail.compute_to_transfer_barriers = 0;
      if (prepare_vulkan_dispatch(
              spec.runtime,
              vulkan_kernel_identity(
                  fused_silu_int16
                      ? VulkanKernelId::QuantizedInt16SiluInputConversion
                  : q8act1
                      ? converted_input_kernel_id(variant.accumulator_storage)
                      : impl->batch_table->first_conversion_kernel.value()),
              {conversion_plan.groups, 1, 1}, correlation,
              impl->q8_conversion_dispatch, {},
              conversion_detail) != VulkanDispatchPrepareStatus::Prepared)
        throw std::length_error(
            "Q8ACT1 conversion timestamp capacity is occupied");
    }

    if (impl->command_encoded) {
      impl->dispatch.adopt_retained_encoding();
      if (impl->q8_conversion_dispatch)
        impl->q8_conversion_dispatch.adopt_retained_encoding();
      if (impl->pre_copy_timing)
        impl->pre_copy_timing.adopt_retained_encoding();
      if (impl->post_copy_timing)
        impl->post_copy_timing.adopt_retained_encoding();
    } else if (spec.deferred_batch_role ==
                   QuantizedVulkanDeferredBatchRole::None &&
               !spec.evaluation_owned_fence &&
               !spec.defer_initial_command_recording &&
               !impl->composed_host_transfers) {
      if (impl->test_control && impl->test_control->before_command_pool_access)
        impl->test_control->before_command_pool_access(
            impl->test_control->context);
      auto access = impl->command.acquire_host_access();
      impl->encode_command(access.command_buffer());
    }
  } catch (...) {
    impl->cancel_device_records_before_submission();
    throw;
  }

  impl->observation = {
      selected_kernel,
      variant,
      dispatch_geometry,
      0,
      demand.transfers,
      demand.transient_device_bytes,
      weight.storage_identity(),
      spec.resident_weight.destination_generation(0),
      geometry.has_scale_payload ? scale.storage_identity() : 0,
      geometry.has_scale_payload
          ? spec.resident_weight.destination_generation(1)
          : 0,
      input.storage_identity,
      bias.storage_identity,
      output.storage_identity,
      impl->dispatch.record().timestamp_query_slot.has_value(),
      static_cast<bool>(impl->command),
      false,
      true,
      true,
      impl->pre_copies.size(),
      impl->post_copies.size(),
      direct_input_members,
      direct_output_members,
      spec.packed_input_generation,
      static_cast<std::size_t>(
          static_cast<bool>(impl->deferred_batch_pre_copy_timing) +
          static_cast<bool>(impl->deferred_batch_post_copy_timing)),
      spec.deferred_batch_role};
  impl->observation.invocation_argument_frames =
      static_cast<std::size_t>(reads_arguments);
  // The first physical tile keeps its input conversion query alongside the
  // GEMM query until submission. The row-tile aggregate below already counts
  // conversion queries for later tiles; include the first one in the same
  // capacity field so the backend plans the complete live query set.
  impl->observation.additional_row_tile_timestamp_query_pairs =
      static_cast<std::size_t>(!!impl->q8_conversion_dispatch);
  impl->observation.borrowed_host_bridge_bytes =
      bridge_scratch ? checked_add(input_bytes, output_bytes,
                                   "Q4.2 borrowed bridge bytes overflow")
                     : 0;
  if (q8act1) {
    impl->observation.q8act1_converted_input = true;
    impl->observation.fused_silu_int16_input = fused_silu_int16;
    impl->observation.q8act1_scratch_bytes =
        converted_input_scratch_layout(variant.accumulator_storage, m, k).bytes;
    impl->observation.q8act1_original_input_storage_identity =
        impl->q8_original_input.storage_identity;
  }
  reservation.active = false;
  return PreparedQuantizedVulkanGemm(std::move(impl));
}

namespace {

// Child tiles settle their own resource claims; only their containing logical
// GEMM may publish the caller's completion route after every tile settles.
class RowTileCompletionRoute final : public QuantizedVulkanGemmCompletionRoute {
public:
  void complete(std::uint64_t, QuantizedVulkanGemmOutcome) noexcept override {}
};

// Restrict a retained tensor to the exact logical rows of one physical tile;
// the original storage and byte offset remain the authority for its lifetime.
TensorHandle row_tile_view(const TensorHandle &whole, std::size_t first_row,
                           std::size_t rows, std::size_t stride,
                           std::size_t width, std::size_t element_bytes) {
  const auto offset_elements = checked_multiply(
      first_row, stride, "packed Vulkan row tile offset overflows");
  const auto elements = checked_row_extent(
      rows, stride, width, "packed Vulkan row tile extent is invalid");
  const auto offset_bytes =
      checked_multiply(offset_elements, element_bytes,
                       "packed Vulkan row tile offset overflows");
  const auto bytes = checked_multiply(elements, element_bytes,
                                      "packed Vulkan row tile bytes overflow");
  const auto shape = checked::try_narrow<std::int64_t>(elements);
  if (!shape)
    throw std::overflow_error("packed Vulkan row tile shape overflows");
  return TensorHandle(TensorDesc(whole.desc().dtype, {shape.value()}),
                      whole.storage(),
                      checked_add(whole.offset_bytes(), offset_bytes,
                                  "packed Vulkan row tile offset overflows"),
                      bytes);
}

} // namespace

// Validate the entire logical operation before slicing, then retain every
// physical tile under CHATEXEC1's pre-submit RAII owner. The first tile alone
// owns the command/fence and caller route; no GPU work begins until all tiles
// and their selected exact-M variants have prepared successfully.
PreparedQuantizedVulkanGemm QuantizedVulkanGemmAuthority::prepare_row_tiles(
    QuantizedVulkanGemmSpec spec, const VulkanBufferSlice *arguments) {
  const auto rows = spec.logical_rows;
  const auto physical_rows = spec.variant.active_rows();
  const auto argument_frame_bytes =
      quantized_vulkan_gemm_argument_frame_bytes(spec);
  const auto aligned_argument_stride = checked::try_align_up(
      argument_frame_bytes,
      std::max<std::size_t>(1, spec.runtime->capability_snapshot()
                                   .min_storage_buffer_offset_alignment));
  if (!aligned_argument_stride)
    throw std::overflow_error("packed projection argument stride overflows");
  const auto argument_stride = aligned_argument_stride.value();
  if (arguments) {
    // The parent is storage for separate descriptors, not one bound SSBO.
    // Validate its whole backing, then apply descriptor limits to a frame.
    validate_vulkan_operand_slice(*arguments, spec.runtime->place(),
                                  arguments->size_bytes, sizeof(std::uint32_t),
                                  "invalid packed invocation argument storage");
    auto first_frame = *arguments;
    first_frame.size_bytes =
        std::min(first_frame.size_bytes, argument_frame_bytes);
    validate_invocation_argument_bank(first_frame, spec.runtime,
                                      argument_frame_bytes /
                                          (2 * sizeof(std::uint32_t)));
    require(physical_rows != 0,
            "packed Vulkan logical row decomposition is invalid");
    const auto last_tile = (rows - 1) / physical_rows;
    const auto argument_bytes = checked_add(
        checked_multiply(last_tile, argument_stride,
                         "packed projection argument extent overflows"),
        argument_frame_bytes, "packed projection argument extent overflows");
    if (argument_bytes > arguments->size_bytes)
      throw std::invalid_argument(
          "packed projection argument bank cannot cover every row tile: " +
          std::to_string(argument_bytes) + " required, " +
          std::to_string(arguments->size_bytes) + " available, rows=" +
          std::to_string(rows) + " physical_rows=" +
          std::to_string(physical_rows));
  }
  require(
      physical_rows && physical_rows <= kQuantizedVulkanMaximumPhysicalRows &&
          rows > physical_rows &&
          spec.deferred_batch_role == QuantizedVulkanDeferredBatchRole::None &&
          (!spec.probe_interval || spec.tuning_probe),
      "packed Vulkan logical row decomposition is invalid");
  if (spec.invocation_argument_root) {
    // Queue-published roots are replaced before every individual tile. A
    // coherent host-published root still needs disjoint storage per tile
    // because all tiles' host writes precede the whole operation.
    const auto root_count = spec.invocation_root_published_in_primary
        ? std::size_t{1}
        : (rows - 1) / physical_rows + 1;
    const auto root_bytes = checked_multiply(
        root_count, sizeof(VulkanBufferInvocationAddress),
        "packed projection root extent overflows");
    require(root_bytes <= spec.invocation_argument_root->size_bytes,
            "packed projection argument roots cannot cover every row tile");
    auto used_roots = *spec.invocation_argument_root;
    used_roots.size_bytes = root_bytes;
    validate_vulkan_operand_slice(
        used_roots, spec.runtime->place(), root_bytes,
        sizeof(std::uint32_t), "invalid packed invocation root storage");
    auto first_root = *spec.invocation_argument_root;
    first_root.size_bytes = sizeof(VulkanBufferInvocationAddress);
    validate_invocation_argument_root(first_root, spec.runtime);
  }
  const auto k = spec.source.logical_k();
  const auto n = spec.source.logical_n();
  const auto input_dtype = activation_dtype(spec.activation.input);
  const auto output_dtype = activation_dtype(spec.activation.output);
  const auto input_bytes_per_element = spec.activation.input_element_bytes;
  const auto output_bytes_per_element = spec.activation.output_element_bytes;
  const auto input_bytes = checked_multiply(
      checked_row_extent(rows, spec.input_row_stride_elements, k,
                         "packed Vulkan logical input extent is invalid"),
      input_bytes_per_element, "packed Vulkan logical input bytes overflow");
  const auto output_bytes = checked_multiply(
      checked_row_extent(rows, spec.output_row_stride_elements, n,
                         "packed Vulkan logical output extent is invalid"),
      output_bytes_per_element, "packed Vulkan logical output bytes overflow");
  validate_tensor(spec.input, input_bytes, input_dtype,
                  "packed Vulkan logical input is invalid");
  validate_tensor(spec.output, output_bytes, output_dtype,
                  "packed Vulkan logical output is invalid");
  if (spec.host_bridge_scratch) {
    validate_tensor(spec.host_bridge_scratch->input, input_bytes, input_dtype,
                    "Q4.2 host bridge input scratch is invalid");
    validate_tensor(spec.host_bridge_scratch->output, output_bytes,
                    output_dtype, "Q4.2 host bridge output scratch is invalid");
    if (spec.host_bridge_scratch->input_staging.is_valid())
      validate_tensor(spec.host_bridge_scratch->input_staging, input_bytes,
                      input_dtype, "Q4.2 host bridge input staging is invalid");
    if (spec.host_bridge_scratch->output_staging.is_valid())
      validate_tensor(spec.host_bridge_scratch->output_staging, output_bytes,
                      output_dtype,
                      "Q4.2 host bridge output staging is invalid");
  }
  // Slicing must not turn an invalid whole-operation member map or truncated
  // member backing into a collection of individually valid partial views.
  if (!spec.members.empty()) {
    std::size_t covered_rows = 0;
    for (const auto &member : spec.members) {
      require(member.packed_row_begin == covered_rows &&
                  member.packed_row_end > covered_rows &&
                  member.packed_row_end <= rows,
              "non-contiguous physical batch rows");
      const auto member_rows = member.packed_row_end - covered_rows;
      validate_tensor(
          member.input,
          checked_multiply(
              checked_multiply(member_rows, k,
                               "packed Vulkan member input extent overflows"),
              input_bytes_per_element,
              "packed Vulkan member input bytes overflow"),
          input_dtype, "Q4.2 batch input binding is invalid");
      validate_tensor(
          member.output,
          checked_multiply(
              checked_multiply(member_rows, n,
                               "packed Vulkan member output extent overflows"),
              output_bytes_per_element,
              "packed Vulkan member output bytes overflow"),
          output_dtype, "Q4.2 batch output binding is invalid");
      covered_rows = member.packed_row_end;
    }
    require(covered_rows == rows,
            "Q4.2 physical batch does not cover active rows");
  }
  const auto tile_count = checked_add(
      rows / physical_rows, static_cast<std::size_t>(rows % physical_rows != 0),
      "packed Vulkan row tile count overflows");
  if (spec.conversion_tile_stride)
    require(spec.conversion_tile_stride % sizeof(std::uint32_t) == 0 &&
                spec.ordered_composition_scratch.is_valid() &&
                spec.ordered_composition_scratch.desc().dtype == TensorDType::UInt32 &&
                tile_count <= spec.ordered_composition_scratch.accessible_size_bytes() /
                                  spec.conversion_tile_stride,
            "packed tiled conversion scratch cannot cover every converter");
  auto parent_route = spec.completion_route;
  auto child_route = std::make_shared<RowTileCompletionRoute>();
  std::vector<PreparedQuantizedVulkanGemm> prepared;
  prepared.reserve(tile_count);
  for (std::size_t begin = 0; begin < rows;) {
    const auto tile_rows = std::min(physical_rows, rows - begin);
    auto tile = spec;
    tile.logical_rows = 0;
    tile.completion_route = child_route;
    tile.defer_initial_command_recording = true;
    tile.probe_interval.reset();
    tile.correlation.command_generation = 0;
    if (spec.probe_interval && spec.ordered_composition_scratch.is_valid()) {
      // Converters in a bounded probe are independent. The last tile
      // borrows only the actual remaining rows, including a one-row tail.
      const auto words =
          quantized_vulkan_int16_input_scratch_layout(1, k).row_stride_words;
      tile.ordered_composition_scratch = row_tile_view(
          spec.ordered_composition_scratch, begin, tile_rows, words, words,
          sizeof(std::uint32_t));
    } else if (spec.conversion_tile_stride) {
      const auto words = spec.conversion_tile_stride / sizeof(std::uint32_t);
      tile.ordered_composition_scratch = row_tile_view(
          spec.ordered_composition_scratch, prepared.size(), 1, words, words,
          sizeof(std::uint32_t));
    }
    tile.input = row_tile_view(spec.input, begin, tile_rows,
                               spec.input_row_stride_elements, k,
                               input_bytes_per_element);
    tile.output = row_tile_view(spec.output, begin, tile_rows,
                                spec.output_row_stride_elements, n,
                                output_bytes_per_element);
    if (spec.host_bridge_scratch) {
      tile.host_bridge_scratch = QuantizedVulkanHostBridgeScratch{
          row_tile_view(spec.host_bridge_scratch->input, begin, tile_rows,
                        spec.input_row_stride_elements, k,
                        input_bytes_per_element),
          row_tile_view(spec.host_bridge_scratch->output, begin, tile_rows,
                        spec.output_row_stride_elements, n,
                        output_bytes_per_element),
          spec.host_bridge_scratch->input_staging.is_valid()
              ? row_tile_view(spec.host_bridge_scratch->input_staging, begin,
                              tile_rows, spec.input_row_stride_elements, k,
                              input_bytes_per_element)
              : TensorHandle{},
          spec.host_bridge_scratch->output_staging.is_valid()
              ? row_tile_view(spec.host_bridge_scratch->output_staging, begin,
                              tile_rows, spec.output_row_stride_elements, n,
                              output_bytes_per_element)
              : TensorHandle{}};
    }
    tile.members.clear();
    for (const auto &member : spec.members) {
      const auto first = std::max(begin, member.packed_row_begin);
      const auto last = std::min(begin + tile_rows, member.packed_row_end);
      if (first >= last)
        continue;
      const auto member_first = first - member.packed_row_begin;
      const auto member_rows = last - first;
      tile.members.push_back(
          {row_tile_view(member.input, member_first, member_rows, k, k,
                         input_bytes_per_element),
           row_tile_view(member.output, member_first, member_rows, n, n,
                         output_bytes_per_element),
           first - begin, last - begin, member.output_mode, member.input_mode,
           member.input_generation});
    }
    if (begin != 0) {
      const auto operation = make_quantized_vulkan_operation_selection(
          tile.source, tile.resident_weight, tile.input, tile.bias, tile.output,
          tile.input_row_stride_elements, tile.output_row_stride_elements,
          tile.n_begin, tile.n_end,
          tile.host_bridge_scratch ? &*tile.host_bridge_scratch : nullptr);
      if (spec.probe_interval) {
        const bool final_short = tile_rows != physical_rows;
        require(!final_short || spec.probe_tail.has_value(),
                "packed tuning schedule lacks its final tile");
        const auto kernel = final_short ? spec.probe_tail->kernel
                                        : selected_kernel_id(spec.variant);
        if (final_short)
          tile.activation = spec.probe_tail->activation;
        tile.variant = select_quantized_vulkan_complete_m_variant(
            tile.source, tile.activation.computation_mode,
            vulkan_activation_storage_mode(tile.activation.input),
            vulkan_activation_storage_mode(tile.activation.output),
            tile_rows, operation, *tile.runtime,
            preferred_tuning_kernel(tile.source, kernel));
        require(selected_kernel_id(tile.variant) == kernel,
                "packed tuning slice changed its candidate");
      } else {
        auto tuned = select_tuned_variant(
            tile.runtime, tile.source, tile.resident_weight,
            spec.variant.identity().computation_mode, tile_rows, operation,
            tile.activation, false, false, tile.converted_input_policy);
        tile.variant = std::move(tuned.variant);
        tile.activation = tuned.activation;
      }
    }
    const auto tile_arguments =
        arguments
            ? std::optional<
                  VulkanBufferSlice>{{arguments->place, arguments->buffer,
                                      checked_add(
                                          arguments->offset_bytes,
                                          checked_multiply(
                                              prepared.size(), argument_stride,
                                              "packed projection argument "
                                              "offset overflows"),
                                          "packed projection argument offset "
                                          "overflows"),
                                      argument_frame_bytes,
                                      arguments->retained_storage}}
            : std::nullopt;
    if (tile.invocation_argument_root &&
        !tile.invocation_root_published_in_primary) {
      // Concurrent host preparation assigns distinct root cells to tiles.
      // Root cells are packed pointers, independent of descriptor alignment.
      tile.invocation_argument_root->offset_bytes = checked_add(
          tile.invocation_argument_root->offset_bytes,
          checked_multiply(prepared.size(),
                           sizeof(VulkanBufferInvocationAddress),
                           "packed projection root offset overflows"),
          "packed projection root offset overflows");
      tile.invocation_argument_root->size_bytes =
          sizeof(VulkanBufferInvocationAddress);
    }
    prepared.push_back(
        prepare_physical(std::move(tile), begin != 0, begin, rows,
                         tile_arguments ? &*tile_arguments : nullptr));
    begin += tile_rows;
  }
  auto &aggregate = prepared.front().impl_->observation;
  aggregate.physical_row_tiles = prepared.size();
  // Direct bindings count logical members, even when one member crosses tile
  // boundaries. Copy commands below count physical operations instead. The
  // whole-member validation and each tile's affine checks cover every row.
  aggregate.direct_input_members = std::count_if(
      spec.members.begin(), spec.members.end(), [](const auto &member) {
        return member.input_mode ==
               QuantizedVulkanGemmMemberInput::DirectAffine;
      });
  aggregate.direct_output_members = std::count_if(
      spec.members.begin(), spec.members.end(), [](const auto &member) {
        return member.output_mode ==
               QuantizedVulkanGemmMemberOutput::DirectAffine;
      });
  for (std::size_t index = 1; index < prepared.size(); ++index) {
    const auto &child = prepared[index].observation();
    const auto &tile = *prepared[index].impl_;
    aggregate.additional_row_tile_timestamp_query_pairs = checked_add(
        aggregate.additional_row_tile_timestamp_query_pairs,
        std::size_t{1} +
            static_cast<std::size_t>(!!tile.q8_conversion_dispatch) +
            static_cast<std::size_t>(!!tile.pre_copy_timing) +
            static_cast<std::size_t>(!!tile.post_copy_timing),
        "packed Vulkan row tile query count overflows");
    aggregate.descriptors =
        checked_add(aggregate.descriptors, child.descriptors,
                    "packed Vulkan row tile descriptor count overflows");
    aggregate.invocation_argument_frames = checked_add(
        aggregate.invocation_argument_frames, child.invocation_argument_frames,
        "packed Vulkan row tile argument observation overflows");
    aggregate.transfers =
        checked_add(aggregate.transfers, child.transfers,
                    "packed Vulkan row tile transfer count overflows");
    aggregate.transient_device_bytes = checked_add(
        aggregate.transient_device_bytes, child.transient_device_bytes,
        "packed Vulkan row tile transient capacity overflows");
    aggregate.q8act1_scratch_bytes =
        checked_add(aggregate.q8act1_scratch_bytes, child.q8act1_scratch_bytes,
                    "packed Vulkan row tile scratch observation overflows");
    aggregate.packed_input_copy_commands = checked_add(
        aggregate.packed_input_copy_commands, child.packed_input_copy_commands,
        "packed Vulkan row tile gather count overflows");
    aggregate.packed_output_copy_commands =
        checked_add(aggregate.packed_output_copy_commands,
                    child.packed_output_copy_commands,
                    "packed Vulkan row tile scatter count overflows");
  }
  // Reserve before moving any child out of its RAII wrapper. Thereafter each
  // move is noexcept, so partial construction cannot orphan a prepared tile.
  prepared.front().impl_->row_tiles.reserve(prepared.size() - 1);
  prepared.front().impl_->logical_rows = rows;
  prepared.front().impl_->probe_interval =
      std::move(spec.probe_interval);
  prepared.front().impl_->completion_route = std::move(parent_route);
  for (std::size_t index = 1; index < prepared.size(); ++index)
    prepared.front().impl_->row_tiles.push_back(
        std::move(prepared[index].impl_));
  return std::move(prepared.front());
}

void QuantizedVulkanGemmAuthority::ensure_operation_capacity(
    const QuantizedVulkanGemmLimits &required) {
  auto &state = *state_;
  std::scoped_lock lock(state.mutex, state.deferred_tables_mutex);
  const auto old = state.active_operations.size();
  const auto count = required.operations;
  if (count > old) {
    // Reserve all fallible storage first; retirement of an existing operation
    // must remain allocation-free even if preparing the new group fails.
    state.live_operations.reserve(count);
    state.free_operations.reserve(count);
    state.active_operations.resize(count);
    for (auto slot = old; slot < count; ++slot)
      state.free_operations.push_back(slot);
    // New indices all exceed the old heap's maximum. Their ascending order
    // preserves the min-heap property, including when the old heap was empty.
    state.limits.operations = count;
  }
  state.limits.descriptors = std::max(state.limits.descriptors, required.descriptors);
  state.limits.transfers = std::max(state.limits.transfers, required.transfers);
}

bool QuantizedVulkanGemmAuthority::try_exchange_workspace(
    WorkspaceBacking &backing) {
  require(backing.limits.operations != 0, "Q4.2 execution limits are incomplete");
  validate_shared_conversion_workspace(backing.converted_input,
                                       backing.converted_input_slot_bytes);
  const auto slots = backing.converted_input_slot_bytes
      ? backing.converted_input.accessible_size_bytes() /
            backing.converted_input_slot_bytes
      : 0;
  std::lock_guard lock(state_->mutex);

  if (!state_->snapshot.accepting || !state_->live_operations.empty())
    return false;
  if (state_->limits.operations != backing.limits.operations)
    state_->prepare_operation_slots(backing.limits.operations);
  std::swap(state_->limits, backing.limits);
  std::swap(state_->shared_converted_input_scratch, backing.converted_input);
  std::swap(state_->shared_converted_input_scratch_slot_bytes,
            backing.converted_input_slot_bytes);
  std::swap(state_->initialized_transient, backing.transient);
  std::swap(state_->serial_shared_conversion, backing.serial_conversion);
  state_->shared_converted_input_scratch_slots = slots;
  return true;
}

QuantizedVulkanGemmSnapshot
QuantizedVulkanGemmAuthority::snapshot() const noexcept {
  std::lock_guard lock(state_->mutex);
  return state_->snapshot;
}

void QuantizedVulkanGemmAuthority::shutdown() noexcept {
  std::lock_guard lock(state_->mutex);
  state_->snapshot.accepting = false;
}

void QuantizedVulkanGemmTestPeer::replace_kernel(
    PreparedQuantizedVulkanGemm &prepared, VulkanKernelId kernel) noexcept {
  if (!prepared.impl_ || !prepared.impl_->dispatch.record_)
    admitted_fault();
  prepared.impl_->dispatch.record_->kernel = vulkan_kernel_identity(kernel);
}

void QuantizedVulkanGemmTestPeer::replace_query_generation(
    PreparedQuantizedVulkanGemm &prepared, std::uint64_t generation) noexcept {
  if (!prepared.impl_ || !prepared.impl_->dispatch.record_)
    admitted_fault();
  prepared.impl_->dispatch.record_->timestamp_query_generation = generation;
}

} // namespace vulformer

#endif
