#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "format/gguf/gguf_document.hpp"
#include "representation/four_bit_import/four_bit_import.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

[[noreturn]] void
representation_invariant_fault(const vulformer::SourceLocation location =
                                   vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("quantized Vulkan device representation", location);
}

std::optional<VulkanKernelId> ordinary_row1_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return VulkanKernelId::QuantizedQ4_KInt16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return VulkanKernelId::QuantizedQ6_KInt16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return VulkanKernelId::QuantizedQ5_0Int16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return VulkanKernelId::QuantizedQ8_0Int16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return VulkanKernelId::QuantizedQ4_0Int16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return VulkanKernelId::QuantizedQ5_1Int16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return VulkanKernelId::QuantizedQ3_KInt16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return VulkanKernelId::QuantizedQ5_KInt16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return VulkanKernelId::QuantizedMxfp4Int16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return VulkanKernelId::QuantizedIQ4_NLInt16InputRow1;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return VulkanKernelId::QuantizedIQ4_XSInt16InputRow1;
  default:
    return std::nullopt;
  }
}

std::optional<VulkanKernelId> ordinary_row1_column1_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return VulkanKernelId::QuantizedQ4_KInt16InputRow1Column1;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return VulkanKernelId::QuantizedQ6_KInt16InputRow1Column1;
  default:
    return std::nullopt;
  }
}

std::optional<VulkanKernelId> ordinary_row1_local64_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return VulkanKernelId::QuantizedQ4_KInt16InputRow1Local64;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return VulkanKernelId::QuantizedQ6_KInt16InputRow1Local64;
  default:
    return std::nullopt;
  }
}

// The wider one-row geometry is a separate exact-shape tuning candidate.
std::optional<VulkanKernelId> ordinary_row1_local128_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return VulkanKernelId::QuantizedQ4_KInt16InputRow1Local128;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return VulkanKernelId::QuantizedQ6_KInt16InputRow1Local128;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return VulkanKernelId::QuantizedQ5_KInt16InputRow1Local128;
  default:
    return std::nullopt;
  }
}

static_assert(sizeof(float) == 4,
              "Q4 private accumulators require 32-bit Float32 storage");

constexpr std::uint32_t kLocalSizeX = 128;
constexpr std::uint32_t kRequiredPushConstantBytes = 64;
constexpr std::uint32_t kRepresentationRevision = 1;

std::atomic_size_t live_prepared_uploads{0};
std::atomic_size_t live_resident_entries{0};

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

std::size_t checked_ceil_divide(std::size_t value, std::size_t divisor,
                                const char *message) {
  const auto result = checked::try_ceil_div(value, divisor);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}

std::uint32_t checked_u32(std::size_t value, const char *message) {
  const auto result = checked::try_narrow<std::uint32_t>(value);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t checked_size(std::uint64_t value, const char *message) {
  const auto result = checked::try_narrow<std::size_t>(value);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

template <class Flags> bool has_all(Flags actual, Flags required) noexcept {
  return (actual & required) == required;
}

std::pair<std::size_t, std::size_t>
format_geometry(QuantizedVulkanPhysicalFormat format) {
  std::optional<std::uint32_t> ggml_type;
  switch (format) {
  case QuantizedVulkanPhysicalFormat::RetainedFloat32:
    ggml_type = 0;
    break;
  case QuantizedVulkanPhysicalFormat::RetainedBf16:
    ggml_type = 30;
    break;
  case QuantizedVulkanPhysicalFormat::GgufF16:
    ggml_type = 1;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ4_0:
    ggml_type = 2;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ5_0:
    ggml_type = 6;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ5_1:
    ggml_type = 7;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ8_0:
    ggml_type = 8;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ4_K:
    ggml_type = 12;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ3_K:
    ggml_type = 11;
    break;
  case QuantizedVulkanPhysicalFormat::GgufIQ4_NL:
    ggml_type = 20;
    break;
  case QuantizedVulkanPhysicalFormat::GgufIQ4_XS:
    ggml_type = 23;
    break;
  case QuantizedVulkanPhysicalFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette geometry is defined by its checked owner");
  case QuantizedVulkanPhysicalFormat::GgufQ5_K:
    ggml_type = 13;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ6_K:
    ggml_type = 14;
    break;
  case QuantizedVulkanPhysicalFormat::Mxfp4E2m1Blocks:
    return {32, 16};
  case QuantizedVulkanPhysicalFormat::Mxfp4E8m0Scales:
    return {32, 1};
  }
  if (ggml_type) {
    const auto geometry = gguf::Document::tensor_type_geometry(*ggml_type);
    if (geometry)
      return {geometry->block_values, geometry->block_bytes};
  }
  throw std::invalid_argument("unknown quantized Vulkan physical format");
}

QuantizedVulkanPhysicalFormat gguf_format(PackedGgufWeightFormat format) {
  switch (format) {
  case PackedGgufWeightFormat::F16:
    return QuantizedVulkanPhysicalFormat::GgufF16;
  case PackedGgufWeightFormat::Q4_0:
    return QuantizedVulkanPhysicalFormat::GgufQ4_0;
  case PackedGgufWeightFormat::Q5_1:
    return QuantizedVulkanPhysicalFormat::GgufQ5_1;
  case PackedGgufWeightFormat::Q5_0:
    return QuantizedVulkanPhysicalFormat::GgufQ5_0;
  case PackedGgufWeightFormat::Q8_0:
    return QuantizedVulkanPhysicalFormat::GgufQ8_0;
  case PackedGgufWeightFormat::Q4_K:
    return QuantizedVulkanPhysicalFormat::GgufQ4_K;
  case PackedGgufWeightFormat::Q3_K:
    return QuantizedVulkanPhysicalFormat::GgufQ3_K;
  case PackedGgufWeightFormat::IQ4_NL:
    return QuantizedVulkanPhysicalFormat::GgufIQ4_NL;
  case PackedGgufWeightFormat::IQ4_XS:
    return QuantizedVulkanPhysicalFormat::GgufIQ4_XS;
  case PackedGgufWeightFormat::Q5_K:
    return QuantizedVulkanPhysicalFormat::GgufQ5_K;
  case PackedGgufWeightFormat::Q6_K:
    return QuantizedVulkanPhysicalFormat::GgufQ6_K;
  case PackedGgufWeightFormat::InternalFourBitPalette:
    return QuantizedVulkanPhysicalFormat::InternalFourBitPalette;
  }
  throw std::invalid_argument("unsupported Q3 packed binding format");
}

const char *gguf_role(PackedGgufTensorRole role) noexcept {
  switch (role) {
  case PackedGgufTensorRole::TokenEmbedding:
    return "token-embedding";
  case PackedGgufTensorRole::AttentionProjection:
    return "attention-projection";
  case PackedGgufTensorRole::FfnProjection:
    return "ffn-projection";
  case PackedGgufTensorRole::OutputProjection:
    return "output-projection";
  case PackedGgufTensorRole::Normalization:
    return "normalization";
  case PackedGgufTensorRole::RetainedFloatingOperation:
    return "retained-floating-operation";
  }
  return "unknown";
}

void validate_device(const QuantizedVulkanSelectedDeviceSnapshot &device,
                     std::size_t descriptor_count) {
  validate_vulkan_compute_capability(device.capability);
  require(device.runtime_identity != 0 &&
              device.physical_device_identity != 0 &&
              device.logical_device_identity != 0,
          "quantized Vulkan selected device identity is incomplete");
  require(device.capability.max_push_constants_size >=
              kRequiredPushConstantBytes,
          "quantized Vulkan push-constant limit is insufficient");
  require(device.capability.max_memory_allocation_count != 0,
          "quantized Vulkan allocation limit is zero");
  require(device.capability.shader_int32 && device.capability.shader_float32,
          "quantized Vulkan baseline 32-bit arithmetic is unavailable");
  require(device.capability.max_workgroup_invocations >= kLocalSizeX &&
              device.capability.max_workgroup_size_x >= kLocalSizeX &&
              device.capability.max_workgroup_size_y >= 1 &&
              device.capability.max_workgroup_size_z >= 1,
          "quantized Vulkan device cannot admit fixed 128 x 1 x 1");
  require(descriptor_count != 0 &&
              descriptor_count <=
                  device.capability.max_per_stage_storage_buffers &&
              descriptor_count <=
                  device.capability.max_descriptor_set_storage_buffers,
          "quantized Vulkan storage descriptor limit is insufficient");
}

void validate_variant_capability(
    const VulkanComputeCapabilitySnapshot &capability) {
  validate_vulkan_compute_capability(capability);
  require(capability.shader_int32 && capability.shader_float32,
          "quantized Vulkan baseline 32-bit arithmetic is unavailable");
  require(capability.max_workgroup_invocations >= kLocalSizeX &&
              capability.max_workgroup_size_x >= kLocalSizeX &&
              capability.max_workgroup_size_y >= 1 &&
              capability.max_workgroup_size_z >= 1 &&
              capability.max_workgroup_count_y >= 1 &&
              capability.max_workgroup_count_z >= 1,
          "quantized Vulkan device cannot admit fixed 128 x 1 x 1");
}

void validate_variant_device(
    const QuantizedVulkanSelectedDeviceSnapshot &device) {
  validate_variant_capability(device.capability);
  require(device.runtime_identity != 0 &&
              device.physical_device_identity != 0 &&
              device.logical_device_identity != 0,
          "quantized Vulkan complete-M device identity is incomplete");
}

const PackedGgufTensorDescriptor &
gguf_descriptor(const PackedGgufWeightBinding &binding) {
  require(binding.is_valid(), "Q3 packed binding is invalid");
  // The package already indexes names. Revalidating one retained descriptor
  // must not scan all tensors for every expert during capacity planning.
  const auto &tensor =
      binding.package()->tensor(std::string(binding.tensor_name()));
  require(&tensor == binding.tensor_identity(),
          "Q3 packed binding tensor is outside its package");
  return tensor;
}

const GptOssSafetensorsTensorDescriptor &
mxfp4_descriptor(const Mxfp4WeightBinding &binding, bool blocks) {
  require(binding.is_valid(), "Q3 MXFP4 binding is invalid");
  const auto identity = blocks ? binding.blocks_tensor_identity()
                               : binding.scales_tensor_identity();
  const auto &tensors = binding.package()->tensors();
  const auto found =
      std::find_if(tensors.begin(), tensors.end(),
                   [&](const auto &tensor) { return &tensor == identity; });
  require(found != tensors.end(), "Q3 MXFP4 tensor is outside its package");
  return *found;
}

struct SourcePayload {
  std::shared_ptr<const void> owner;
  std::shared_ptr<const four_bit_import::Owner> palette_owner;
  const std::byte *data = nullptr;
  std::size_t bytes = 0;
  const void *storage_identity = nullptr;
  const void *tensor_identity = nullptr;
  std::size_t source_offset = 0;
  std::string tensor_name;
  std::string tensor_role;
  std::vector<std::uint64_t> container_shape;
  QuantizedVulkanPhysicalFormat format =
      QuantizedVulkanPhysicalFormat::GgufQ5_0;
  QuantizedVulkanPayloadRole role = QuantizedVulkanPayloadRole::PackedWeight;
  std::size_t block_values = 0;
  std::size_t encoded_block_bytes = 0;
  std::size_t blocks_per_row = 0;
  std::size_t row_stride_bytes = 0;
  std::size_t first_row = 0;
  std::uint32_t representation_revision = kRepresentationRevision;
};

bool same_payload_key(const SourcePayload &left,
                      const SourcePayload &right) noexcept {
  return left.data == right.data && left.bytes == right.bytes &&
         left.source_offset == right.source_offset &&
         left.tensor_name == right.tensor_name &&
         left.tensor_role == right.tensor_role &&
         left.container_shape == right.container_shape &&
         left.format == right.format && left.role == right.role &&
         left.block_values == right.block_values &&
         left.encoded_block_bytes == right.encoded_block_bytes &&
         left.blocks_per_row == right.blocks_per_row &&
         left.row_stride_bytes == right.row_stride_bytes &&
         left.palette_owner == right.palette_owner &&
         left.first_row == right.first_row &&
         left.representation_revision == right.representation_revision;
}

} // namespace

struct QuantizedVulkanSourceAuthority::State {
  std::shared_ptr<const void> package_owner;
  const void *package_identity = nullptr;
  std::string package_key;
  std::string pair_key;
  std::array<SourcePayload, 2> payloads;
  std::size_t payload_count = 0;
  std::size_t logical_n = 0;
  std::size_t logical_k = 0;
};

namespace {

bool same_source(const QuantizedVulkanSourceAuthority::State &left,
                 const QuantizedVulkanSourceAuthority::State &right) noexcept {
  if (left.package_identity != right.package_identity ||
      left.package_key != right.package_key ||
      left.pair_key != right.pair_key ||
      left.payload_count != right.payload_count ||
      left.logical_n != right.logical_n || left.logical_k != right.logical_k)
    return false;
  for (std::size_t index = 0; index < left.payload_count; ++index)
    if (!same_payload_key(left.payloads[index], right.payloads[index]))
      return false;
  return true;
}

void validate_source(const QuantizedVulkanSourceAuthority::State &source) {
  require(source.package_owner && source.package_identity &&
              !source.package_key.empty() &&
              (source.payload_count == 1 || source.payload_count == 2) &&
              source.logical_n != 0 && source.logical_k != 0,
          "quantized Vulkan source authority is invalid");
  for (std::size_t index = 0; index < source.payload_count; ++index) {
    const auto &payload = source.payloads[index];
    require(payload.owner && payload.data && payload.bytes != 0 &&
                payload.storage_identity && payload.tensor_identity &&
                !payload.tensor_name.empty() && !payload.tensor_role.empty() &&
                !payload.container_shape.empty() &&
                payload.representation_revision != 0,
            "quantized Vulkan source payload authority is invalid");
    if (payload.format ==
        QuantizedVulkanPhysicalFormat::InternalFourBitPalette) {
      const auto &palette = payload.palette_owner;
      require(palette && payload.role == QuantizedVulkanPayloadRole::PackedWeight,
              "common palette Vulkan source owner is missing");
      const auto &plan = palette->plan();
      const auto resident = palette->bytes();
      const auto row_stride = checked_multiply(
          plan.layout.groups_per_row, plan.layout.group_width / 2,
          "common palette Vulkan index row overflows");
      require(payload.data == reinterpret_cast<const std::byte *>(
                                  resident.data()) &&
                  payload.bytes == resident.size() &&
                  payload.bytes == plan.resident_bytes &&
                  payload.storage_identity == palette.get() &&
                  payload.source_offset == 0 &&
                  payload.representation_revision == 1 &&
                  source.logical_k == plan.layout.logical_k &&
                  payload.first_row < plan.layout.rows &&
                  source.logical_n <= plan.layout.rows - payload.first_row &&
                  payload.block_values == plan.layout.group_width &&
                  payload.encoded_block_bytes == plan.layout.group_width / 2 &&
                  payload.blocks_per_row == plan.layout.groups_per_row &&
                  payload.row_stride_bytes == row_stride,
              "common palette Vulkan source extent differs from owner plan");
      continue;
    }
    require(!payload.palette_owner && payload.first_row == 0,
            "ordinary Vulkan source contains palette state");
    const auto [block_values, encoded_bytes] = format_geometry(payload.format);
    require(payload.block_values == block_values &&
                payload.encoded_block_bytes == encoded_bytes,
            "quantized Vulkan source block geometry is invalid");
    require(payload.blocks_per_row ==
                checked_ceil_divide(source.logical_k, block_values,
                                    "quantized Vulkan source block divisor"),
            "quantized Vulkan source block count is invalid");
    require(payload.row_stride_bytes ==
                    checked_multiply(payload.blocks_per_row, encoded_bytes,
                                     "quantized Vulkan source row overflow") &&
                payload.bytes ==
                    checked_multiply(source.logical_n, payload.row_stride_bytes,
                                     "quantized Vulkan source extent overflow"),
            "quantized Vulkan source extent is invalid");
  }
  if (source.payload_count == 2) {
    require(!source.pair_key.empty() &&
                source.payloads[0].role ==
                    QuantizedVulkanPayloadRole::Mxfp4Blocks &&
                source.payloads[1].role ==
                    QuantizedVulkanPayloadRole::Mxfp4Scales &&
                source.payloads[0].tensor_identity !=
                    source.payloads[1].tensor_identity,
            "quantized Vulkan MXFP4 pair authority is invalid");
    const auto first_range = bytes::try_address_range(source.payloads[0].data,
                                                      source.payloads[0].bytes);
    const auto second_range = bytes::try_address_range(
        source.payloads[1].data, source.payloads[1].bytes);
    if (!first_range || !second_range)
      throw std::overflow_error("MXFP4 source range overflow");
    require(!bytes::ranges_overlap(first_range.value(), second_range.value()),
            "quantized Vulkan MXFP4 source ranges overlap");
  } else {
    require(source.pair_key.empty() &&
                source.payloads[0].role ==
                    QuantizedVulkanPayloadRole::PackedWeight,
            "quantized Vulkan single source authority is invalid");
  }
}

std::shared_ptr<TensorStorage>
prepare_transfer_upload(const SourcePayload &payload,
                        const QuantizedVulkanPaddedExtent &extent) {
  std::shared_ptr<void> owner;
  const std::byte *data = payload.data;
  if (extent.padding_bytes == 0) {
    // The immutable source already has the required physical extent.
    owner = std::shared_ptr<void>(payload.owner,
                                  const_cast<std::byte *>(payload.data));
  } else {
    // Construct the only needed padded payload after cache capacity has been
    // reserved; both cases then use one read-only transfer view.
    auto padded = std::make_shared<std::vector<std::byte>>(
        extent.physical_bytes, std::byte{0});
    std::memcpy(padded->data(), payload.data, extent.logical_bytes);
    data = padded->data();
    owner = std::shared_ptr<void>(padded, padded->data());
  }
  auto upload = TensorStorage::make_host_read_only_external_view(
      Place::local_cpu(), TensorMemoryKind::HostPageable, std::move(owner), data,
      extent.physical_bytes);
  validate_quantized_vulkan_padding(
      {static_cast<const TensorStorage &>(*upload).host_ptr(),
       extent.physical_bytes},
      extent.logical_bytes);
  return upload;
}

QuantizedVulkanCacheLimits
demand_for(const QuantizedVulkanSourceAuthority::State &source) {
  validate_source(source);
  QuantizedVulkanCacheLimits result;
  result.slots = 1;
  result.payloads = source.payload_count;
  result.descriptors = source.payload_count;
  result.transfers = source.payload_count;
  for (std::size_t index = 0; index < source.payload_count; ++index) {
    const auto extent =
        derive_quantized_vulkan_padded_extent(source.payloads[index].bytes);
    result.retained_source_bytes =
        checked_add(result.retained_source_bytes, source.payloads[index].bytes,
                    "quantized Vulkan retained source bytes overflow");
    result.resident_device_bytes =
        checked_add(result.resident_device_bytes, extent.physical_bytes,
                    "quantized Vulkan resident device bytes overflow");
    result.preparing_host_upload_bytes =
        checked_add(result.preparing_host_upload_bytes, extent.physical_bytes,
                    "quantized Vulkan host upload bytes overflow");
    result.preparing_device_staging_bytes = checked_add(
        result.preparing_device_staging_bytes, extent.physical_bytes,
        "quantized Vulkan staging bytes overflow");
  }
  return result;
}

PhysicalBridgeContract h2d_contract(const TensorStorage &destination) {
  return {PhysicalBridgeKind::HostToDevice,
          ServingExecutionDomain::Cpu,
          Place::local_cpu(),
          PhysicalMemoryKind::HostPageable,
          ServingExecutionDomain::Device,
          destination.place(),
          PhysicalMemoryKind::DeviceLocal};
}

} // namespace

std::optional<VulkanKernelId> quantized_vulkan_int16_row1_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  return ordinary_row1_kernel_id(format);
}

std::optional<VulkanKernelId> quantized_vulkan_int16_row1_local64_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  return ordinary_row1_local64_kernel_id(format);
}

std::optional<VulkanKernelId> quantized_vulkan_int16_row1_local128_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  return ordinary_row1_local128_kernel_id(format);
}

QuantizedVulkanPaddedExtent
derive_quantized_vulkan_padded_extent(std::size_t logical_bytes) {
  if (logical_bytes == 0)
    throw std::invalid_argument("quantized Vulkan logical payload is empty");
  const auto remainder = logical_bytes % 4;
  const auto padding = remainder == 0 ? 0 : 4 - remainder;
  return {logical_bytes, padding,
          checked_add(logical_bytes, padding,
                      "quantized Vulkan padded extent overflow")};
}

void validate_quantized_vulkan_padding(std::span<const std::byte> physical,
                                       std::size_t logical_bytes) {
  const auto extent = derive_quantized_vulkan_padded_extent(logical_bytes);
  require(physical.size() == extent.physical_bytes,
          "quantized Vulkan physical extent mismatch");
  require(extent.padding_bytes <= 3,
          "quantized Vulkan padding exceeds final-word allowance");
  require(std::all_of(physical.begin() + logical_bytes, physical.end(),
                      [](std::byte value) { return value == std::byte{0}; }),
          "quantized Vulkan padding is not zero");
}

QuantizedVulkanSelectedDeviceSnapshot
selected_quantized_vulkan_device(const VulkanRuntime &runtime) {
  return {
      runtime.capability_snapshot(),     runtime.place(),
      runtime.runtime_identity(),        runtime.physical_device_identity(),
      runtime.logical_device_identity(), runtime.compute_queue_family_index()};
}

namespace {

QuantizedVulkanKernelPhysicalFormat
kernel_format(const QuantizedVulkanSourceAuthority &source) {
  require(static_cast<bool>(source),
          "quantized Vulkan complete-M source authority is invalid");
  if (source.payload_count() == 1) {
    switch (source.format(0)) {
    case QuantizedVulkanPhysicalFormat::RetainedFloat32:
      return QuantizedVulkanKernelPhysicalFormat::RetainedFloat32;
    case QuantizedVulkanPhysicalFormat::RetainedBf16:
      return QuantizedVulkanKernelPhysicalFormat::RetainedBf16;
    case QuantizedVulkanPhysicalFormat::GgufF16:
      return QuantizedVulkanKernelPhysicalFormat::GgufF16;
    case QuantizedVulkanPhysicalFormat::GgufQ4_0:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ4_0;
    case QuantizedVulkanPhysicalFormat::GgufQ5_0:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ5_0;
    case QuantizedVulkanPhysicalFormat::GgufQ5_1:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ5_1;
    case QuantizedVulkanPhysicalFormat::GgufQ8_0:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ8_0;
    case QuantizedVulkanPhysicalFormat::GgufQ4_K:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ4_K;
    case QuantizedVulkanPhysicalFormat::GgufQ3_K:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ3_K;
    case QuantizedVulkanPhysicalFormat::GgufIQ4_NL:
      return QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL;
    case QuantizedVulkanPhysicalFormat::GgufIQ4_XS:
      return QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS;
    case QuantizedVulkanPhysicalFormat::InternalFourBitPalette:
      return QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette;
    case QuantizedVulkanPhysicalFormat::GgufQ5_K:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ5_K;
    case QuantizedVulkanPhysicalFormat::GgufQ6_K:
      return QuantizedVulkanKernelPhysicalFormat::GgufQ6_K;
    case QuantizedVulkanPhysicalFormat::Mxfp4E2m1Blocks:
    case QuantizedVulkanPhysicalFormat::Mxfp4E8m0Scales:
      break;
    }
  } else if (source.payload_count() == 2 &&
             source.format(0) ==
                 QuantizedVulkanPhysicalFormat::Mxfp4E2m1Blocks &&
             source.format(1) ==
                 QuantizedVulkanPhysicalFormat::Mxfp4E8m0Scales &&
             source.role(0) == QuantizedVulkanPayloadRole::Mxfp4Blocks &&
             source.role(1) == QuantizedVulkanPayloadRole::Mxfp4Scales) {
    return QuantizedVulkanKernelPhysicalFormat::Mxfp4;
  }
  throw std::invalid_argument(
      "quantized Vulkan complete-M source format is unsupported");
}

void validate_computation_mode(ComputationMode computation_mode) {
  require(valid_computation_mode(computation_mode),
          "unknown quantized Vulkan computation mode");
}

struct Int8Tile {
  std::uint32_t local = 0;
  std::uint32_t columns = 0;
  std::uint32_t rows = 0;
};

// Decodes the compiled int8 tile identity for resource and dispatch checks.
constexpr Int8Tile
packed_workgroup_tile(QuantizedVulkanWorkgroupGeometry geometry) noexcept {
  switch (geometry) {
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile8Column2Local32:
    return {32, 2, 8};
  case QuantizedVulkanWorkgroupGeometry::Int16BlockKRowTile16Column2Local32:
    return {32, 2, 16};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile1Column2Local32:
    return {32, 2, 1};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile1Column1Local32:
    return {32, 1, 1};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile1Column2Local64:
    return {64, 2, 1};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile1Column2Local128:
    return {128, 2, 1};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile8Column2Local64:
    return {64, 2, 8};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile8Column1Local32:
    return {32, 1, 8};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile8Column1Local64:
    return {64, 1, 8};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile4Column2Local32:
    return {32, 2, 4};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile4Column2Local64:
    return {64, 2, 4};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile4Column1Local32:
    return {32, 1, 4};
  case QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile4Column1Local64:
    return {64, 1, 4};
  case QuantizedVulkanWorkgroupGeometry::Int16CooperativeRowTile8Column16Local64:
    return {64, 16, 8};
  case QuantizedVulkanWorkgroupGeometry::Int16CooperativeRowTile8Column64Local256:
    return {256, 64, 8};
  case QuantizedVulkanWorkgroupGeometry::Int16CooperativeRowTile24Column64Local256:
    return {256, 64, 24};
  case QuantizedVulkanWorkgroupGeometry::
      Int16CooperativeMatrixRowTile16Column64Local32:
    return {kInt16MatrixTileLocalSize, kInt16MatrixTileColumns,
            kInt16MatrixTileRows};
  case QuantizedVulkanWorkgroupGeometry::Int16CooperativeMatrixRowTile16Column64Local64:
    return {kInt16MatrixTileLocalSize64, kInt16MatrixTileColumns,
            kInt16MatrixTileRows};
  case QuantizedVulkanWorkgroupGeometry::Int16RegisterTile32x64:
    return {kInt16RegisterTileLanes, kInt16RegisterTileColumns,
            kInt16RegisterTileRows};
  case QuantizedVulkanWorkgroupGeometry::Int16RegisterTile64x64:
    return {kInt16RegisterTileLanes, kInt16RegisterTileColumns,
            kInt16RegisterTile64Rows};
  case QuantizedVulkanWorkgroupGeometry::PackedPrefillMatrix128x128:
    return {kQ4KPrefillMatrix128.rows, kQ4KPrefillMatrix128.columns,
            kQ4KPrefillMatrix128.rows};
  case QuantizedVulkanWorkgroupGeometry::PackedPrefillMatrix128x64:
    return {kQ6KPrefillMatrix128.rows, kQ6KPrefillMatrix128.columns,
            kQ6KPrefillMatrix128.rows};
  case QuantizedVulkanWorkgroupGeometry::PackedPrefillMatrix256x128:
    return {kPackedPrefillMatrix256.rows, kPackedPrefillMatrix256.columns,
            kPackedPrefillMatrix256.rows};
  default:
    return {};
  }
}

// Returns the compile-time row fan-out for a Q5_0 split-K family.
std::size_t
scalar_q5_0_row_tile(QuantizedVulkanWorkgroupGeometry geometry) noexcept {
  if (const auto tile = packed_workgroup_tile(geometry); tile.rows != 0)
    return tile.rows;
  switch (geometry) {
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile6Local32:
    return 6;
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local32:
  case QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64:
    return 8;
  default:
    return 0;
  }
}

bool is_int16_register_tile(QuantizedVulkanWorkgroupGeometry geometry) {
  return geometry == QuantizedVulkanWorkgroupGeometry::Int16RegisterTile32x64 ||
         geometry == QuantizedVulkanWorkgroupGeometry::Int16RegisterTile64x64;
}

void validate_variant_identity(
    const QuantizedVulkanCompleteMVariantIdentity &identity) {
  if (is_int16_register_tile(identity.workgroup_geometry)) {
    const auto shared_bytes = identity.workgroup_geometry ==
            QuantizedVulkanWorkgroupGeometry::Int16RegisterTile64x64
        ? kInt16RegisterTile64SharedBytes : kInt16RegisterTileSharedBytes;
    const bool supported_format =
        identity.physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ4_K ||
        (identity.physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ6_K &&
         identity.workgroup_geometry ==
             QuantizedVulkanWorkgroupGeometry::Int16RegisterTile64x64);
    require(supported_format &&
                identity.accumulator_storage ==
                    QuantizedVulkanAccumulatorStorageKind::
                        QuantizedInputInt16Float32 &&
                identity.computation_mode == ComputationMode::Performance &&
                identity.row_capacity == identity.compiled_active_rows &&
                identity.row_capacity > kInt16RegisterTileRows &&
                std::has_single_bit(identity.row_capacity) &&
                identity.required_shared_bytes == shared_bytes,
            "packed INT16 register tile identity is malformed");
    return;
  }
  switch (identity.physical_format) {
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    break;
  default:
    throw std::invalid_argument(
        "unknown quantized Vulkan kernel physical format");
  }
  require(valid_activation_storage_mode(identity.activation_storage) &&
              valid_activation_storage_mode(
                  identity.output_activation_storage),
          "quantized Vulkan activation storage is invalid");
  validate_computation_mode(identity.computation_mode);
  require(identity.complete_m_semantic_revision ==
              kQuantizedVulkanCompleteMSemanticRevision,
          "unknown quantized Vulkan complete-M semantic revision");
  switch (identity.accumulator_storage) {
  case QuantizedVulkanAccumulatorStorageKind::CooperativeMatrixFloat32: {
    using Format = QuantizedVulkanKernelPhysicalFormat;
    using Tile = QuantizedVulkanWorkgroupGeometry;
    const bool q4 = identity.physical_format == Format::GgufQ4_K;
    const bool q6 = identity.physical_format == Format::GgufQ6_K;
    require((q4 || q6) &&
                (identity.workgroup_geometry == Tile::PackedPrefillMatrix256x128 ||
                 (q4 && identity.workgroup_geometry == Tile::PackedPrefillMatrix128x128) ||
                 (q6 && identity.workgroup_geometry == Tile::PackedPrefillMatrix128x64)) &&
                identity.activation_storage == ActivationStorageMode::Float32 &&
                identity.output_activation_storage == ActivationStorageMode::Float32 &&
                identity.computation_mode == ComputationMode::Performance &&
                identity.row_capacity == identity.compiled_active_rows,
            "packed prefill matrix identity is invalid");
    return;
  }
  case QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32:
  case QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32: {
    const auto tile = packed_workgroup_tile(identity.workgroup_geometry);
    require(
        (identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ4_0 ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ5_1 ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ6_K ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ4_K ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ3_K ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ5_K ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::Mxfp4 ||
         identity.physical_format ==
             QuantizedVulkanKernelPhysicalFormat::GgufQ8_0 ||
         (identity.accumulator_storage == QuantizedVulkanAccumulatorStorageKind::
                                               QuantizedInputInt16Float32 &&
          (identity.physical_format ==
               QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL ||
           identity.physical_format ==
               QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS))) &&
            identity.computation_mode == ComputationMode::Performance &&
            tile.rows != 0 && identity.row_capacity == 32 &&
            identity.compiled_active_rows != 0 &&
            identity.compiled_active_rows <= 32 &&
            identity.required_shared_bytes ==
                (identity.workgroup_geometry ==
                         QuantizedVulkanWorkgroupGeometry::
                             Int16CooperativeRowTile8Column16Local64
                     ? (identity.physical_format ==
                                    QuantizedVulkanKernelPhysicalFormat::
                                        GgufQ4_K ||
                                identity.physical_format ==
                                    QuantizedVulkanKernelPhysicalFormat::
                                        GgufQ6_K
                            ? 4736u
                            : 4480u)
                 : identity.workgroup_geometry ==
                         QuantizedVulkanWorkgroupGeometry::
                             Int16CooperativeRowTile8Column64Local256
                     ? (identity.physical_format ==
                                QuantizedVulkanKernelPhysicalFormat::GgufQ4_K
                            ? 12416u
                            : 11392u)
                 : identity.workgroup_geometry ==
                         QuantizedVulkanWorkgroupGeometry::
                             Int16CooperativeRowTile24Column64Local256
                     ? 15744u
                 : identity.workgroup_geometry ==
                         QuantizedVulkanWorkgroupGeometry::
                             Int16CooperativeMatrixRowTile16Column64Local32
                     ? kInt16MatrixTileSharedBytes
                 : identity.workgroup_geometry ==
                         QuantizedVulkanWorkgroupGeometry::
                             Int16CooperativeMatrixRowTile16Column64Local64
                     ? (identity.physical_format ==
                                QuantizedVulkanKernelPhysicalFormat::GgufQ6_K
                            ? kQ6KInt16MatrixTileSharedBytes
                            : kInt16MatrixTileSharedBytes)
                     : 2 * tile.rows * tile.local * sizeof(float)),
        "Q8ACT1 complete-M variant is malformed");
    return;
  }
  case QuantizedVulkanAccumulatorStorageKind::
      WorkgroupQuantizedInputInt16Float32: {
    const auto tile = packed_workgroup_tile(identity.workgroup_geometry);
    require(identity.physical_format ==
                QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
                identity.computation_mode == ComputationMode::Performance &&
                identity.activation_storage == ActivationStorageMode::Float32 &&
                tile.local == 256 && tile.columns == 64 && tile.rows == 8 &&
                identity.row_capacity == 32 &&
                identity.compiled_active_rows >= 8 &&
                identity.compiled_active_rows <= 32 &&
                identity.required_shared_bytes == 13440,
            "direct-input INT16 complete-M variant is malformed");
    return;
  }
  case QuantizedVulkanAccumulatorStorageKind::FunctionPrivateFloat32:
    require((identity.row_capacity == 4 || identity.row_capacity == 8 ||
             identity.row_capacity == 16 || identity.row_capacity == 32) &&
                identity.required_shared_bytes == 0 &&
                identity.compiled_active_rows != 0 &&
                identity.compiled_active_rows <= identity.row_capacity &&
                identity.workgroup_geometry ==
                    QuantizedVulkanWorkgroupGeometry::PrivateOutputLane128,
            "quantized Vulkan function-private variant is malformed");
    return;
  case QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32:
    require(identity.physical_format ==
                QuantizedVulkanKernelPhysicalFormat::GgufQ5_0,
            "quantized Vulkan workgroup-reduced format is malformed");
    if (identity.workgroup_geometry ==
        QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64) {
      require(identity.row_capacity == 1 &&
                  identity.compiled_active_rows == 1 &&
                  identity.required_shared_bytes == 4 * 64 * sizeof(float),
              "quantized Vulkan M=1 workgroup variant is malformed");
      return;
    }
    const auto scalar_row_tile =
        scalar_q5_0_row_tile(identity.workgroup_geometry);
    if (scalar_row_tile != 0) {
      const auto local_size = identity.workgroup_geometry ==
                                      QuantizedVulkanWorkgroupGeometry::
                                          BlockKScalarRowTile8Local64
                                  ? 64u
                                  : 32u;
      require(identity.row_capacity == 32 &&
                  identity.compiled_active_rows == scalar_row_tile &&
                  identity.required_shared_bytes ==
                      scalar_row_tile * local_size * sizeof(float),
              "quantized Vulkan scalar row-tile variant is malformed");
      return;
    }
    require(
        identity.workgroup_geometry == QuantizedVulkanWorkgroupGeometry::
                                           BlockKRowTile1OutputTile4Local64 &&
            identity.row_capacity == 32 && identity.compiled_active_rows >= 2 &&
            identity.compiled_active_rows <= 32 &&
            identity.required_shared_bytes == 1 * 4 * 64 * sizeof(float),
        "quantized Vulkan workgroup-reduced variant is malformed");
    return;
  }
  throw std::invalid_argument(
      "unknown quantized Vulkan accumulator storage kind");
}

// Selects the canonical Q5_0 candidate before the legacy variant identity is
// frozen, so later preparation cannot reconstruct the computation mode or
// capability.
VulkanKernelSelectionAuthority
select_q5_0_requirement(const QuantizedVulkanSourceAuthority &source,
                        ComputationMode computation_mode,
                        ActivationStorageMode input_storage,
                        ActivationStorageMode output_storage,
                        std::size_t active_rows,
                        const QuantizedVulkanOperationSelection &operation,
                        const VulkanComputeCapabilitySnapshot &capability,
                        std::optional<VulkanKernelId> preferred) {
  const auto request = make_quantized_vulkan_kernel_selection_request(
      source, computation_mode, input_storage, output_storage, active_rows,
      operation);
  if (preferred && is_q5_0_int8_kernel(*preferred))
    return select_vulkan_kernel_requirement(
        q8act1_vulkan_kernel_requirement_registry(), request, capability,
        preferred);
  if (preferred && is_int16_input_kernel(*preferred))
    return select_vulkan_kernel_requirement(
        kvr1_5_vulkan_kernel_requirement_registry(*preferred), request, capability,
        preferred);
  // Keep the established M=8 fallback while the widened scalar artifacts
  // participate in measurement at larger M. Larger rows retain their prior
  // deterministic fallback when timing is unavailable or exhausted.
  if (!preferred && active_rows == 8)
    for (const auto &candidate : q5_0_vulkan_kernel_requirement_registry())
      if (candidate.kernel ==
              VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal32 &&
          vulkan_kernel_requirement_is_eligible(candidate, request,
                                                capability)) {
        preferred = candidate.kernel;
        break;
      }
  return select_vulkan_kernel_requirement(
      q5_0_vulkan_kernel_requirement_registry(), request, capability,
      preferred);
}

// Admits the tuned family when every reduced endpoint has a supported
// representation; uint16-backed BFloat16 retains the same Float32 arithmetic.
bool uses_q5_0_optimized_numeric_family(
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage,
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  if (input_storage == ActivationStorageMode::Float32 &&
      output_storage == ActivationStorageMode::Float32)
    return valid_computation_mode(computation_mode);
  if (input_storage != output_storage &&
      input_storage != ActivationStorageMode::Float32 &&
      output_storage != ActivationStorageMode::Float32)
    return false;
  const auto uses = [&](ActivationStorageMode mode) {
    return input_storage == mode || output_storage == mode;
  };
  return capability.storage_buffer_16bit &&
         (!uses(ActivationStorageMode::Float16) || capability.float16) &&
         (!uses(ActivationStorageMode::BFloat16) || capability.bfloat16 ||
          capability.shader_int16);
}

// Projects the selected canonical kernel into the established complete-M
// identity retained by existing cache, preparation, and execution owners.
void bind_q5_0_requirement(QuantizedVulkanCompleteMVariantIdentity &identity,
                           const VulkanKernelRequirement &requirement,
                           std::size_t active_rows) {
  identity.required_shared_bytes = requirement.required_shared_bytes;
  switch (requirement.kernel) {
  case VulkanKernelId::QuantizedQ5_0Int8InputDirect:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row8:
  case VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row8:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row8:
  case VulkanKernelId::QuantizedQ5_0Int8Local32Column2Row4:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row4:
  case VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row4:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row4:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32;
    identity.workgroup_geometry = static_cast<QuantizedVulkanWorkgroupGeometry>(
        static_cast<unsigned>(QuantizedVulkanWorkgroupGeometry::
                                  Q8ActBlockKRowTile8Column2Local32) +
        static_cast<unsigned>(requirement.kernel) -
        static_cast<unsigned>(VulkanKernelId::QuantizedQ5_0Int8InputDirect));
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows, "Q8ACT1 active M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0Int16InputDirect:
  case VulkanKernelId::QuantizedQ5_0Int16InputRow16:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
    identity.workgroup_geometry =
        is_ordinary_int16_row16_kernel(requirement.kernel)
            ? QuantizedVulkanWorkgroupGeometry::
                  Int16BlockKRowTile16Column2Local32
            : QuantizedVulkanWorkgroupGeometry::
                  Q8ActBlockKRowTile8Column2Local32;
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows, "KVR1.3 active M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
    identity.workgroup_geometry = QuantizedVulkanWorkgroupGeometry::
        Int16CooperativeRowTile8Column16Local64;
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows, "KVR1.7 cooperative active M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64:
  case VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
    identity.workgroup_geometry = QuantizedVulkanWorkgroupGeometry::
        Int16CooperativeRowTile8Column64Local256;
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows,
        "KVR1.7 large cooperative active M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
    identity.workgroup_geometry = QuantizedVulkanWorkgroupGeometry::
        Int16CooperativeRowTile24Column64Local256;
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows,
        "KVR1.7 row-24 cooperative active M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64:
    identity.accumulator_storage = QuantizedVulkanAccumulatorStorageKind::
        WorkgroupQuantizedInputInt16Float32;
    identity.workgroup_geometry = QuantizedVulkanWorkgroupGeometry::
        Int16CooperativeRowTile8Column64Local256;
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows,
        "KVR1.7 direct-input active M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32;
    identity.workgroup_geometry =
        QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64;
    identity.row_capacity = 1;
    identity.compiled_active_rows = 1;
    return;
  case VulkanKernelId::QuantizedQ5_0RowTile1OutputTile4BlockKLocal64:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32;
    identity.workgroup_geometry =
        QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64;
    identity.row_capacity = 32;
    identity.compiled_active_rows =
        checked_u32(std::bit_ceil(active_rows),
                    "quantized Vulkan compiled M is not shader-addressable");
    return;
  case VulkanKernelId::QuantizedQ5_0ScalarRowTile6BlockKLocal32:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32;
    identity.workgroup_geometry =
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile6Local32;
    identity.row_capacity = 32;
    identity.compiled_active_rows = 6;
    return;
  case VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal32:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32;
    identity.workgroup_geometry =
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local32;
    identity.row_capacity = 32;
    identity.compiled_active_rows = 8;
    return;
  case VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal64:
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::WorkgroupReducedFloat32;
    identity.workgroup_geometry =
        QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64;
    identity.row_capacity = 32;
    identity.compiled_active_rows = 8;
    return;
  default:
    throw std::invalid_argument(
        "Q5_0 selection returned a non-Q5_0 kernel requirement");
  }
}

struct ResolvedCompleteMVariant {
  QuantizedVulkanCompleteMVariantIdentity identity;
  VulkanKernelSelectionAuthority kernel_selection;
};

// Resolves computation mode, capability, and shape once; public classification
// and runtime selection consume the same result without reconstructing a
// choice.
ResolvedCompleteMVariant
resolve_complete_m_variant(const QuantizedVulkanSourceAuthority &source,
                           ComputationMode computation_mode,
                           ActivationStorageMode input_storage,
                           ActivationStorageMode output_storage,
                           std::size_t active_rows,
                           const QuantizedVulkanOperationSelection &operation,
                           const VulkanComputeCapabilitySnapshot &capability,
                           std::optional<VulkanKernelId> preferred =
                               std::nullopt) {
  const auto physical_format = kernel_format(source);
  const bool prefill_matrix =
      preferred && is_packed_prefill_matrix_kernel(*preferred) &&
      ((physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ4_K &&
        (*preferred == VulkanKernelId::QuantizedQ4_KPrefillMatrixRow128 ||
         *preferred == VulkanKernelId::QuantizedQ4_KPrefillMatrixRow256)) ||
       (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ6_K &&
        (*preferred == VulkanKernelId::QuantizedQ6_KPrefillMatrixRow128 ||
         *preferred == VulkanKernelId::QuantizedQ6_KPrefillMatrixRow256)));
  const bool preferred_row1 =
      preferred && (ordinary_row1_kernel_id(physical_format) == preferred ||
                    ordinary_row1_column1_kernel_id(physical_format) ==
                        preferred ||
                    ordinary_row1_local64_kernel_id(physical_format) ==
                        preferred ||
                    ordinary_row1_local128_kernel_id(physical_format) ==
                        preferred);
  const bool preferred_iq4_int16 =
      (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL &&
       (preferred == VulkanKernelId::QuantizedIQ4_NLInt16InputDirect ||
        preferred == VulkanKernelId::QuantizedIQ4_NLInt16InputRow16)) ||
      (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS &&
       (preferred == VulkanKernelId::QuantizedIQ4_XSInt16InputDirect ||
        preferred == VulkanKernelId::QuantizedIQ4_XSInt16InputRow16));
  require(
      !preferred || prefill_matrix || preferred_row1 || preferred_iq4_int16 ||
          physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ4_0 &&
           (*preferred == VulkanKernelId::QuantizedQ4_0Int8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ4_0Int16InputDirect)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_1 &&
           (*preferred == VulkanKernelId::QuantizedQ5_1Int8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ5_1Int16InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ5_1Int16InputRow16)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ6_K &&
           (*preferred == VulkanKernelId::QuantizedQ6_KInt8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ6_KInt16InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ6_KInt16InputRow1 ||
            *preferred == VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64 ||
            *preferred == VulkanKernelId::QuantizedQ6_KInt16InputRow16 ||
            *preferred == VulkanKernelId::QuantizedQ6_KInt16RegisterTile64x64 ||
            *preferred ==
                VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ4_K &&
           (*preferred == VulkanKernelId::QuantizedQ4_KInt8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16InputRow1 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16InputRow16 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16InputRow4 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16RegisterTile32x64 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16RegisterTile64x64 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64 ||
            *preferred == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16 ||
            *preferred ==
                VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ3_K &&
           (*preferred == VulkanKernelId::QuantizedQ3_KInt8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ3_KInt16InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ3_KInt16InputRow16)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_K &&
           (*preferred == VulkanKernelId::QuantizedQ5_KInt8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ5_KInt16InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ5_KInt16InputRow16 ||
            *preferred == VulkanKernelId::QuantizedQ5_KInt16InputRow4 ||
            *preferred == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64 ||
            *preferred == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::Mxfp4 &&
           (*preferred == VulkanKernelId::QuantizedMxfp4Int8InputDirect ||
            *preferred == VulkanKernelId::QuantizedMxfp4Int16InputDirect)) ||
          (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ8_0 &&
           (*preferred == VulkanKernelId::QuantizedQ8_0Int8InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ8_0Int16InputDirect ||
            *preferred == VulkanKernelId::QuantizedQ8_0Int16InputRow16 ||
            *preferred == VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16)),
      "preferred packed kernel requires its source format");
  validate_computation_mode(computation_mode);
  require(valid_activation_storage_mode(input_storage) &&
              valid_activation_storage_mode(output_storage),
          "quantized Vulkan activation storage is invalid");
  require(supported_activation_computation_pair(input_storage,
                                                computation_mode) &&
              supported_activation_computation_pair(output_storage,
                                                    computation_mode),
          "Correctness computation mode requires Float32 activation storage");
  validate_variant_capability(capability);
  const bool register_tile =
      preferred && is_int16_register_tile_kernel(*preferred);
  require(active_rows != 0 &&
              active_rows <=
                  (register_tile || prefill_matrix
                       ? kInt16RegisterTileMaximumRows
                       : 32u),
          "quantized Vulkan complete-M active rows exceed kernel capacity");
  require(operation.input_row_stride_elements >= source.logical_k() &&
              operation.output_row_stride_elements >= source.logical_n() &&
              operation.n_begin < operation.n_end &&
              operation.n_end <= source.logical_n(),
          "quantized Vulkan operation selection facts are invalid");

  ResolvedCompleteMVariant resolved;
  auto &identity = resolved.identity;
  identity.physical_format = physical_format;
  identity.activation_storage = input_storage;
  identity.output_activation_storage = output_storage;
  identity.computation_mode = computation_mode;
  identity.complete_m_semantic_revision =
      kQuantizedVulkanCompleteMSemanticRevision;
  if (prefill_matrix) {
    const auto request = make_quantized_vulkan_kernel_selection_request(
        source, computation_mode, input_storage, output_storage, active_rows,
        operation);
    resolved.kernel_selection = select_vulkan_kernel_requirement(
        kvr1_5_vulkan_kernel_requirement_registry(*preferred), request,
        capability, preferred);
    using Tile = QuantizedVulkanWorkgroupGeometry;
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::CooperativeMatrixFloat32;
    identity.workgroup_geometry =
        *preferred == VulkanKernelId::QuantizedQ4_KPrefillMatrixRow128
            ? Tile::PackedPrefillMatrix128x128
        : *preferred == VulkanKernelId::QuantizedQ6_KPrefillMatrixRow128
            ? Tile::PackedPrefillMatrix128x64
            : Tile::PackedPrefillMatrix256x128;
    identity.row_capacity = checked_u32(active_rows, "packed prefill M exceeds shader range");
    identity.compiled_active_rows = identity.row_capacity;
    identity.required_shared_bytes =
        resolved.kernel_selection.requirement().required_shared_bytes;
  } else if (physical_format == QuantizedVulkanKernelPhysicalFormat::GgufQ5_0 &&
      !preferred_row1 &&
      uses_q5_0_optimized_numeric_family(
          computation_mode, input_storage, output_storage, capability)) {
    resolved.kernel_selection = select_q5_0_requirement(
        source, computation_mode, input_storage, output_storage, active_rows,
        operation, capability, preferred);
    bind_q5_0_requirement(identity, resolved.kernel_selection.requirement(),
                          active_rows);
  } else if (preferred_row1 || preferred_iq4_int16 ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ8_0 &&
              (preferred == VulkanKernelId::QuantizedQ8_0Int8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ8_0Int16InputDirect ||
               preferred == VulkanKernelId::QuantizedQ8_0Int16InputRow16 ||
               preferred ==
                   VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16)) ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ4_0 &&
              (preferred == VulkanKernelId::QuantizedQ4_0Int8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ4_0Int16InputDirect)) ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ5_1 &&
              (preferred == VulkanKernelId::QuantizedQ5_1Int8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ5_1Int16InputDirect ||
               preferred == VulkanKernelId::QuantizedQ5_1Int16InputRow16)) ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ6_K &&
              (preferred == VulkanKernelId::QuantizedQ6_KInt8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ6_KInt16InputDirect ||
               preferred == VulkanKernelId::QuantizedQ6_KInt16InputRow1 ||
               preferred == VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64 ||
               preferred == VulkanKernelId::QuantizedQ6_KInt16InputRow16 ||
               preferred ==
                   VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16)) ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ4_K &&
              (preferred == VulkanKernelId::QuantizedQ4_KInt8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ4_KInt16InputDirect ||
               preferred == VulkanKernelId::QuantizedQ4_KInt16InputRow1 ||
               preferred == VulkanKernelId::QuantizedQ4_KInt16InputRow16 ||
               preferred == VulkanKernelId::QuantizedQ4_KInt16InputRow4 ||
               preferred == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64 ||
               preferred == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64 ||
               preferred ==
                   VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16 ||
               preferred ==
                   VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64)) ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ3_K &&
              (preferred == VulkanKernelId::QuantizedQ3_KInt8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ3_KInt16InputDirect ||
               preferred == VulkanKernelId::QuantizedQ3_KInt16InputRow16)) ||
             (physical_format ==
                  QuantizedVulkanKernelPhysicalFormat::GgufQ5_K &&
              (preferred == VulkanKernelId::QuantizedQ5_KInt8InputDirect ||
               preferred == VulkanKernelId::QuantizedQ5_KInt16InputDirect ||
               preferred == VulkanKernelId::QuantizedQ5_KInt16InputRow16 ||
               preferred == VulkanKernelId::QuantizedQ5_KInt16InputRow4 ||
               preferred == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64 ||
               preferred == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64)) ||
             (physical_format == QuantizedVulkanKernelPhysicalFormat::Mxfp4 &&
              (preferred == VulkanKernelId::QuantizedMxfp4Int8InputDirect ||
               preferred == VulkanKernelId::QuantizedMxfp4Int16InputDirect))) {
    const auto request = make_quantized_vulkan_kernel_selection_request(
        source, computation_mode, input_storage, output_storage, active_rows,
        operation);
    resolved.kernel_selection =
        is_int16_input_kernel(*preferred)
            ? select_vulkan_kernel_requirement(
                  kvr1_5_vulkan_kernel_requirement_registry(*preferred),
                  request, capability, preferred)
            : select_vulkan_kernel_requirement(
                  physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::GgufQ4_0
                      ? q8ext2_vulkan_kernel_requirement_registry()
                  : physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::GgufQ5_1
                      ? q8ext3_vulkan_kernel_requirement_registry()
                  : physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::GgufQ6_K
                      ? q8ext4_vulkan_kernel_requirement_registry()
                  : physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::GgufQ4_K
                      ? q8ext5_vulkan_kernel_requirement_registry()
                  : physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::GgufQ3_K
                      ? q3_k_int8_vulkan_kernel_requirement_registry()
                  : physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::GgufQ5_K
                      ? q8ext7b_vulkan_kernel_requirement_registry()
                  : physical_format ==
                          QuantizedVulkanKernelPhysicalFormat::Mxfp4
                      ? q8ext6_vulkan_kernel_requirement_registry()
                      : q8ext1_vulkan_kernel_requirement_registry(),
                  request, capability, preferred);
    identity.accumulator_storage =
        is_int16_input_kernel(*preferred)
            ? QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32
            : QuantizedVulkanAccumulatorStorageKind::QuantizedInputFloat32;
    identity.workgroup_geometry =
        preferred && is_ordinary_int16_row1_local128_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Q8ActBlockKRowTile1Column2Local128
        : preferred && is_ordinary_int16_row1_local64_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Q8ActBlockKRowTile1Column2Local64
        : preferred && is_ordinary_int16_row1_column1_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Q8ActBlockKRowTile1Column1Local32
        : is_ordinary_int16_row4_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::Q8ActBlockKRowTile4Column2Local32
        : is_int16_matrix_tile_local64_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Int16CooperativeMatrixRowTile16Column64Local64
        : is_int16_matrix_tile_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Int16CooperativeMatrixRowTile16Column64Local32
        : preferred && is_ordinary_int16_row16_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Int16BlockKRowTile16Column2Local32
        : preferred_row1 ? QuantizedVulkanWorkgroupGeometry::
                               Q8ActBlockKRowTile1Column2Local32
        : *preferred == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64
            ? QuantizedVulkanWorkgroupGeometry::
                  Int16CooperativeRowTile8Column64Local256
        : is_int16_cooperative_kernel(*preferred)
            ? QuantizedVulkanWorkgroupGeometry::
                  Int16CooperativeRowTile8Column16Local64
            : QuantizedVulkanWorkgroupGeometry::
                  Q8ActBlockKRowTile8Column2Local32;
    identity.required_shared_bytes =
        resolved.kernel_selection.requirement().required_shared_bytes;
    identity.row_capacity = 32;
    identity.compiled_active_rows = checked_u32(
        active_rows, "packed int8 active M is not shader-addressable");
  } else if (register_tile) {
    const auto request = make_quantized_vulkan_kernel_selection_request(
        source, computation_mode, input_storage, output_storage, active_rows,
        operation);
    resolved.kernel_selection = select_vulkan_kernel_requirement(
        kvr1_5_vulkan_kernel_requirement_registry(*preferred), request,
        capability, preferred);
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::QuantizedInputInt16Float32;
    identity.workgroup_geometry =
        *preferred == VulkanKernelId::QuantizedQ4_KInt16RegisterTile32x64
            ? QuantizedVulkanWorkgroupGeometry::Int16RegisterTile32x64
            : QuantizedVulkanWorkgroupGeometry::Int16RegisterTile64x64;
    identity.row_capacity = checked_u32(
        std::bit_ceil(active_rows), "INT16 register tile capacity overflows");
    identity.compiled_active_rows = identity.row_capacity;
    identity.required_shared_bytes =
        resolved.kernel_selection.requirement().required_shared_bytes;
  } else {
    identity.accumulator_storage =
        QuantizedVulkanAccumulatorStorageKind::FunctionPrivateFloat32;
    identity.row_capacity =
        physical_format ==
                QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette
            ? (active_rows <= 4 ? 4 : 32)
        : active_rows <= 4    ? 4
        : active_rows <= 8    ? 8
        : active_rows <= 16   ? 16
                             : 32;
    identity.compiled_active_rows = checked_u32(
        physical_format ==
                QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette
            ? active_rows
            : std::bit_ceil(active_rows),
        "quantized Vulkan compiled M is not shader-addressable");
  }
  validate_variant_identity(identity);
  require(identity.required_shared_bytes <=
              capability.max_compute_shared_memory_size,
          "quantized Vulkan workgroup storage limit is insufficient");
  return resolved;
}

} // namespace

// Loading format is independent of whether a floating candidate exists; the
// tuner must enumerate legal int8 candidates even for a logical packed-K tail.
QuantizedVulkanKernelPhysicalFormat
quantized_vulkan_kernel_physical_format(
    const QuantizedVulkanSourceAuthority &source) {
  return kernel_format(source);
}

std::size_t quantized_vulkan_descriptor_offset_alignment(
    std::size_t offset_bytes) noexcept {
  if (offset_bytes == 0)
    return std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 1);
  return offset_bytes & (~offset_bytes + 1);
}

VulkanKernelSelectionRequest make_quantized_vulkan_kernel_selection_request(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation) {
  require(static_cast<bool>(source),
          "quantized Vulkan kernel selection source is invalid");
  require(operation.input_row_stride_elements >= source.logical_k() &&
              operation.output_row_stride_elements >= source.logical_n() &&
              operation.n_begin < operation.n_end &&
              operation.n_end <= source.logical_n(),
          "quantized Vulkan kernel operation selection is invalid");
  return {VulkanKernelOperationFamily::QuantizedProjection,
          input_storage,
          output_storage,
          computation_mode,
          active_rows,
          source.logical_k(),
          source.logical_n(),
          source.blocks_per_row(0),
          operation.weight_descriptor_alignment_bytes,
          operation.scale_descriptor_alignment_bytes,
          operation.input_descriptor_alignment_bytes,
          operation.bias_descriptor_alignment_bytes,
          operation.output_descriptor_alignment_bytes,
          source.logical_k() % 32 == 0,
          operation.input_row_stride_elements != source.logical_k(),
          operation.output_row_stride_elements != source.logical_n(),
          operation.has_bias,
          operation.n_begin != 0 || operation.n_end != source.logical_n(),
          false};
}

VulkanKernelSelectionRequest make_quantized_vulkan_kernel_selection_request(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode,
    std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation) {
  return make_quantized_vulkan_kernel_selection_request(
      source, computation_mode, ActivationStorageMode::Float32,
      ActivationStorageMode::Float32, active_rows, operation);
}

QuantizedVulkanCompleteMVariantAuthority::
    QuantizedVulkanCompleteMVariantAuthority(
        std::size_t active_rows,
        QuantizedVulkanCompleteMVariantIdentity identity,
        QuantizedVulkanSelectedDeviceSnapshot device,
        std::shared_ptr<const void> source_authority,
        QuantizedVulkanOperationSelection operation,
        VulkanKernelSelectionAuthority kernel_selection) noexcept
    : active_rows_(active_rows), identity_(identity), device_(device),
      source_authority_(std::move(source_authority)), operation_(operation),
      kernel_selection_(std::move(kernel_selection)) {}

QuantizedVulkanCompleteMVariantAuthority::operator bool() const noexcept {
  return active_rows_ != 0;
}

std::size_t
QuantizedVulkanCompleteMVariantAuthority::active_rows() const noexcept {
  return active_rows_;
}

const QuantizedVulkanCompleteMVariantIdentity &
QuantizedVulkanCompleteMVariantAuthority::identity() const noexcept {
  return identity_;
}

bool QuantizedVulkanCompleteMVariantAuthority::authenticates(
    const QuantizedVulkanCompleteMVariantIdentity &candidate) const noexcept {
  return *this && identity_ == candidate;
}

bool QuantizedVulkanCompleteMVariantAuthority::authenticates_device(
    const QuantizedVulkanSelectedDeviceSnapshot &candidate) const noexcept {
  return *this && device_ == candidate;
}

bool QuantizedVulkanCompleteMVariantAuthority::authenticates_source(
    const QuantizedVulkanSourceAuthority &candidate) const noexcept {
  return *this && source_authority_ && candidate.state_ &&
         source_authority_.get() == candidate.state_.get();
}

bool QuantizedVulkanCompleteMVariantAuthority::authenticates_operation(
    const QuantizedVulkanOperationSelection &candidate) const noexcept {
  const auto satisfies = [](std::size_t actual,
                            std::size_t guaranteed) noexcept {
    return std::has_single_bit(actual) && std::has_single_bit(guaranteed) &&
           actual >= guaranteed;
  };
  return *this &&
         operation_.input_row_stride_elements ==
             candidate.input_row_stride_elements &&
         operation_.output_row_stride_elements ==
             candidate.output_row_stride_elements &&
         operation_.n_begin == candidate.n_begin &&
         operation_.n_end == candidate.n_end &&
         operation_.has_bias == candidate.has_bias &&
         satisfies(candidate.weight_descriptor_alignment_bytes,
                   operation_.weight_descriptor_alignment_bytes) &&
         satisfies(candidate.scale_descriptor_alignment_bytes,
                   operation_.scale_descriptor_alignment_bytes) &&
         satisfies(candidate.input_descriptor_alignment_bytes,
                   operation_.input_descriptor_alignment_bytes) &&
         (!operation_.has_bias ||
          satisfies(candidate.bias_descriptor_alignment_bytes,
                    operation_.bias_descriptor_alignment_bytes)) &&
         satisfies(candidate.output_descriptor_alignment_bytes,
                   operation_.output_descriptor_alignment_bytes);
}

const VulkanKernelSelectionAuthority *
QuantizedVulkanCompleteMVariantAuthority::kernel_selection() const noexcept {
  return kernel_selection_ ? &kernel_selection_ : nullptr;
}

QuantizedVulkanCompleteMVariantIdentity
classify_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanComputeCapabilitySnapshot &capability) {
  return resolve_complete_m_variant(source, computation_mode, input_storage,
                                    output_storage, active_rows, operation,
                                    capability)
      .identity;
}

QuantizedVulkanCompleteMVariantIdentity
classify_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanComputeCapabilitySnapshot &capability) {
  return classify_quantized_vulkan_complete_m_variant(
      source, computation_mode, ActivationStorageMode::Float32,
      ActivationStorageMode::Float32, active_rows, operation, capability);
}

QuantizedVulkanCompleteMVariantIdentity
classify_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const VulkanComputeCapabilitySnapshot &capability) {
  return classify_quantized_vulkan_complete_m_variant(
      source, computation_mode, active_rows,
      {source.logical_k(), source.logical_n(), 0, source.logical_n(),
       quantized_vulkan_descriptor_offset_alignment(0),
       quantized_vulkan_descriptor_offset_alignment(0),
       quantized_vulkan_descriptor_offset_alignment(0), std::size_t{1},
       quantized_vulkan_descriptor_offset_alignment(0), false},
      capability);
}

QuantizedVulkanCompleteMVariantAuthority
select_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanRuntime &runtime,
    std::optional<VulkanKernelId> preferred) {
  const auto device = selected_quantized_vulkan_device(runtime);
  validate_variant_device(device);
  auto resolved = resolve_complete_m_variant(
      source, computation_mode, input_storage, output_storage, active_rows,
      operation, device.capability, preferred);
  return {active_rows, std::move(resolved.identity),
          device,      source.state_,
          operation,   std::move(resolved.kernel_selection)};
}

QuantizedVulkanCompleteMVariantAuthority
select_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanRuntime &runtime) {
  return select_quantized_vulkan_complete_m_variant(
      source, computation_mode, ActivationStorageMode::Float32,
      ActivationStorageMode::Float32, active_rows, operation, runtime);
}

QuantizedVulkanCompleteMVariantAuthority
select_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const VulkanRuntime &runtime) {
  return select_quantized_vulkan_complete_m_variant(
      source, computation_mode, active_rows,
      {source.logical_k(), source.logical_n(), 0, source.logical_n(),
       quantized_vulkan_descriptor_offset_alignment(0),
       quantized_vulkan_descriptor_offset_alignment(0),
       quantized_vulkan_descriptor_offset_alignment(0), std::size_t{1},
       quantized_vulkan_descriptor_offset_alignment(0), false},
      runtime);
}

void authenticate_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanCompleteMVariantAuthority &authority,
    const QuantizedVulkanCompleteMVariantIdentity &candidate) {
  require(static_cast<bool>(authority),
          "quantized Vulkan complete-M variant authority is invalid");
  validate_variant_identity(candidate);
  require(authority.authenticates(candidate),
          "quantized Vulkan complete-M variant identity mismatch");
}

QuantizedVulkanDeviceRequirements::QuantizedVulkanDeviceRequirements(
    QuantizedVulkanCompleteMVariantAuthority variant, std::size_t n_begin,
    std::size_t n_end, std::size_t storage_buffer_descriptors,
    std::size_t largest_storage_range_bytes,
    std::size_t requested_device_local_bytes,
    std::size_t storage_buffer_offset) noexcept
    : variant_(variant), n_begin_(n_begin), n_end_(n_end),
      storage_buffer_descriptors_(storage_buffer_descriptors),
      largest_storage_range_bytes_(largest_storage_range_bytes),
      requested_device_local_bytes_(requested_device_local_bytes),
      storage_buffer_offset_(storage_buffer_offset) {}

const QuantizedVulkanCompleteMVariantAuthority &
QuantizedVulkanDeviceRequirements::variant() const noexcept {
  return variant_;
}

QuantizedVulkanDeviceRequirements make_quantized_vulkan_device_requirements(
    const VulkanRuntime &runtime,
    QuantizedVulkanCompleteMVariantAuthority variant, std::size_t n_begin,
    std::size_t n_end, std::size_t storage_buffer_descriptors,
    std::size_t largest_storage_range_bytes,
    std::size_t requested_device_local_bytes,
    std::size_t storage_buffer_offset) {
  require(static_cast<bool>(variant),
          "quantized Vulkan complete-M variant authority is invalid");
  QuantizedVulkanDeviceRequirements requirements(
      std::move(variant), n_begin, n_end, storage_buffer_descriptors,
      largest_storage_range_bytes, requested_device_local_bytes,
      storage_buffer_offset);
  (void)validate_quantized_vulkan_minimum_profile(runtime, requirements);
  return requirements;
}

QuantizedVulkanDispatchGeometry validate_quantized_vulkan_minimum_profile(
    const VulkanRuntime &runtime,
    const QuantizedVulkanDeviceRequirements &requirements) {
  const auto device = selected_quantized_vulkan_device(runtime);
  require(requirements.variant_ &&
              requirements.variant_.authenticates_device(device),
          "quantized Vulkan complete-M selected device changed");
  authenticate_quantized_vulkan_complete_m_variant(
      requirements.variant_, requirements.variant_.identity_);
  validate_device(device, requirements.storage_buffer_descriptors_);
  require(requirements.n_end_ > requirements.n_begin_,
          "quantized Vulkan dispatch range is empty");
  require(requirements.variant_.active_rows_ <=
              requirements.variant_.identity_.row_capacity,
          "quantized Vulkan active rows exceed row capacity");
  const auto workgroup_geometry =
      requirements.variant_.identity_.workgroup_geometry;
  const auto scalar_row_tile = scalar_q5_0_row_tile(workgroup_geometry);
  const auto &identity = requirements.variant_.identity_;
  const bool bucketed_rows =
      (identity.accumulator_storage ==
           QuantizedVulkanAccumulatorStorageKind::FunctionPrivateFloat32 &&
       identity.physical_format !=
           QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette) ||
      workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64;
  require(scalar_row_tile != 0 ||
              (bucketed_rows ? std::bit_ceil(requirements.variant_.active_rows_)
                             : requirements.variant_.active_rows_) ==
                  identity.compiled_active_rows,
          "quantized Vulkan compiled row capacity differs from authority");
  require(requirements.variant_.identity_.required_shared_bytes <=
              device.capability.max_compute_shared_memory_size,
          "quantized Vulkan workgroup storage limit is insufficient");
  const auto n_width = requirements.n_end_ - requirements.n_begin_;
  const bool output_tile_4 =
      workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::BlockKOutputTile4Local64 ||
      workgroup_geometry ==
          QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64;
  const auto packed_tile = packed_workgroup_tile(workgroup_geometry);
  const bool q8_block_k = packed_tile.rows != 0;
  const auto local_size_x =
      workgroup_geometry ==
              QuantizedVulkanWorkgroupGeometry::BlockKScalarRowTile8Local64
          ? 64u
      : q8_block_k           ? packed_tile.local
      : scalar_row_tile != 0 ? 32u
      : output_tile_4        ? 64u
                             : kLocalSizeX;
  const auto outputs_per_group = q8_block_k             ? packed_tile.columns
                                 : scalar_row_tile != 0 ? 1u
                                 : output_tile_4        ? 4u
                                                        : kLocalSizeX;
  const auto output_groups = checked_ceil_divide(
      n_width, outputs_per_group, "quantized Vulkan dispatch divisor is zero");
  // Packed integer-dot shaders flatten the column group and row tile into
  // WorkGroupID.x. Keep their row fan-out explicit here; the Q5_0 scalar
  // helper also recognizes these tiles, but its name hides that contract.
  const auto row_tile_rows = q8_block_k ? packed_tile.rows : scalar_row_tile;
  const auto row_groups =
      row_tile_rows != 0
          ? checked_ceil_divide(requirements.variant_.active_rows_,
                                row_tile_rows,
                                "quantized Vulkan row-tile divisor is zero")
      : workgroup_geometry ==
              QuantizedVulkanWorkgroupGeometry::BlockKRowTile1OutputTile4Local64
          ? checked_ceil_divide(requirements.variant_.active_rows_, 1,
                                "quantized Vulkan row-tile divisor is zero")
          : 1;
  const bool two_dimensional_dispatch =
      is_int16_register_tile(workgroup_geometry) ||
      identity.accumulator_storage ==
          QuantizedVulkanAccumulatorStorageKind::CooperativeMatrixFloat32;
  const auto groups_x =
      two_dimensional_dispatch
          ? output_groups
          : checked_multiply(
                output_groups, row_groups,
                "quantized Vulkan flattened dispatch group count overflow");
  const auto groups_y = two_dimensional_dispatch ? row_groups : 1;
  const QuantizedVulkanDispatchGeometry dispatch{
      local_size_x,
      1,
      1,
      checked_u32(groups_x, "quantized Vulkan groupCountX overflow"),
      checked_u32(groups_y, "quantized Vulkan groupCountY overflow"),
      1};
  require(dispatch.group_count_x <= device.capability.max_workgroup_count_x &&
              dispatch.group_count_y <=
                  device.capability.max_workgroup_count_y &&
              dispatch.group_count_z <= device.capability.max_workgroup_count_z,
          "quantized Vulkan dispatch exceeds device limits");
  require(requirements.largest_storage_range_bytes_ != 0 &&
              requirements.largest_storage_range_bytes_ <=
                  device.capability.single_storage_buffer_limit(),
          "quantized Vulkan descriptor range exceeds device limit");
  require(requirements.requested_device_local_bytes_ != 0 &&
              requirements.requested_device_local_bytes_ <=
                  device.capability.device_local_capacity_bytes,
          "quantized Vulkan allocation exceeds device limit");
  require(requirements.storage_buffer_offset_ %
                  device.capability.min_storage_buffer_offset_alignment ==
              0,
          "quantized Vulkan descriptor offset is misaligned");
  checked_u32(requirements.n_begin_,
              "quantized Vulkan n_begin is not shader-addressable");
  checked_u32(requirements.n_end_,
              "quantized Vulkan n_end is not shader-addressable");
  checked_u32(requirements.largest_storage_range_bytes_,
              "quantized Vulkan descriptor range is not shader-addressable");
  // Descriptor offsets are VkDeviceSize values and may select subranges above
  // 4 GiB in a model-wide arena. Shader addressing remains relative to the
  // descriptor range, whose size and logical indices are checked above.
  (void)checked_add(requirements.storage_buffer_offset_,
                    requirements.largest_storage_range_bytes_,
                    "quantized Vulkan descriptor end overflow");
  return dispatch;
}

QuantizedVulkanSourceAuthority::QuantizedVulkanSourceAuthority(
    std::shared_ptr<const State> state) noexcept
    : state_(std::move(state)) {}

QuantizedVulkanSourceAuthority::operator bool() const noexcept {
  return static_cast<bool>(state_);
}

std::size_t QuantizedVulkanSourceAuthority::payload_count() const noexcept {
  return state_ ? state_->payload_count : 0;
}

QuantizedVulkanPhysicalFormat
QuantizedVulkanSourceAuthority::format(std::size_t payload) const {
  if (!state_ || payload >= state_->payload_count)
    throw std::out_of_range("quantized Vulkan source payload index");
  return state_->payloads[payload].format;
}

QuantizedVulkanPayloadRole
QuantizedVulkanSourceAuthority::role(std::size_t payload) const {
  if (!state_ || payload >= state_->payload_count)
    throw std::out_of_range("quantized Vulkan source payload index");
  return state_->payloads[payload].role;
}

std::size_t QuantizedVulkanSourceAuthority::logical_n() const noexcept {
  return state_ ? state_->logical_n : 0;
}

std::size_t QuantizedVulkanSourceAuthority::logical_k() const noexcept {
  return state_ ? state_->logical_k : 0;
}

std::size_t
QuantizedVulkanSourceAuthority::blocks_per_row(std::size_t payload) const {
  if (!state_ || payload >= state_->payload_count)
    throw std::out_of_range("quantized Vulkan source payload index");
  return state_->payloads[payload].blocks_per_row;
}

std::optional<QuantizedVulkanFourBitPaletteLayout>
QuantizedVulkanSourceAuthority::four_bit_palette_layout() const {
  if (!state_ || state_->payload_count != 1 ||
      !state_->payloads[0].palette_owner)
    return std::nullopt;
  const auto &payload = state_->payloads[0];
  const auto &plan = payload.palette_owner->plan();
  const auto offsets = four_bit_import::contiguous_payload_layout(plan);
  return QuantizedVulkanFourBitPaletteLayout{
      plan.layout.group_width,
      plan.layout.groups_per_row,
      payload.row_stride_bytes,
      offsets.metadata_offset,
      offsets.palette_offset,
      payload.first_row,
      plan.layout.rows};
}

std::size_t QuantizedVulkanSourceAuthority::logical_payload_bytes(
    std::size_t payload) const {
  if (!state_ || payload >= state_->payload_count)
    throw std::out_of_range("quantized Vulkan source payload index");
  return state_->payloads[payload].bytes;
}

const std::byte *
QuantizedVulkanSourceAuthority::payload_data(std::size_t payload) const {
  if (!state_ || payload >= state_->payload_count)
    throw std::out_of_range("quantized Vulkan source payload index");
  return state_->payloads[payload].data;
}

const std::string &
QuantizedVulkanSourceAuthority::package_identity() const noexcept {
  static const std::string empty;
  return state_ ? state_->package_key : empty;
}

const std::string &
QuantizedVulkanSourceAuthority::tensor_identity(std::size_t payload) const {
  if (!state_ || payload >= state_->payload_count)
    throw std::out_of_range("quantized Vulkan source payload index");
  return state_->payloads[payload].tensor_name;
}

const std::string &
QuantizedVulkanSourceAuthority::pair_identity() const noexcept {
  static const std::string empty;
  return state_ ? state_->pair_key : empty;
}

bool QuantizedVulkanSourceAuthority::same_identity(
    const QuantizedVulkanSourceAuthority &other) const noexcept {
  return state_ && other.state_ && same_source(*state_, *other.state_);
}

bool same_quantized_vulkan_resident_payloads(
    const QuantizedVulkanSourceAuthority &left,
    const QuantizedVulkanSourceAuthority &right) noexcept {
  if (left.payload_count() == 1 && right.payload_count() == 1 &&
      left.format(0) == QuantizedVulkanPhysicalFormat::InternalFourBitPalette &&
      right.format(0) == QuantizedVulkanPhysicalFormat::InternalFourBitPalette)
    return left.package_identity() == right.package_identity() &&
           left.payload_data(0) == right.payload_data(0) &&
           left.logical_payload_bytes(0) == right.logical_payload_bytes(0);
  return left.same_identity(right);
}

QuantizedVulkanSourceAuthority
make_quantized_vulkan_source_authority(const PackedGgufWeightBinding &binding) {
  const auto &tensor = gguf_descriptor(binding);
  const bool matrix = tensor.logical_shape.size() == 2 &&
                      binding.container_expert_count() == 1 &&
                      binding.container_expert_index() == 0;
  const bool expert_matrix =
      tensor.logical_shape.size() == 3 &&
      tensor.logical_shape[2] == binding.container_expert_count() &&
      binding.container_expert_index() < binding.container_expert_count();
  const bool palette_slice =
      binding.format() == PackedGgufWeightFormat::InternalFourBitPalette;
  require((matrix || expert_matrix) &&
              tensor.logical_shape[0] == binding.logical_k() &&
              binding.logical_n() <= tensor.logical_shape[1],
          "Q3 packed binding container shape mismatch");
  if (!palette_slice) {
    // A fused projection can expose disjoint output-row views. Offsets are
    // relative to the selected expert's matrix, including for one tensor
    // spread across a retained multi-file checkpoint.
    const auto row_bytes = binding.physical_row_bytes();
    constexpr auto message = "Vulkan GGUF output-row range overflows";
    const auto matrix_bytes = checked_multiply(tensor.logical_shape[1], row_bytes, message);
    const auto first = checked_add(
        tensor.storage_offset,
        checked_multiply(binding.container_expert_index(), matrix_bytes, message), message);
    require(binding.storage_offset() >= first,
            "Vulkan GGUF output rows precede their matrix");
    const auto relative = binding.storage_offset() - first;
    require(relative <= matrix_bytes && relative % row_bytes == 0 &&
                binding.payload_bytes() <= matrix_bytes - relative,
            "Vulkan GGUF output rows exceed their matrix");
  }
  auto state = std::make_shared<QuantizedVulkanSourceAuthority::State>();
  state->package_owner =
      std::shared_ptr<const void>(binding.package(), binding.package().get());
  state->package_identity = binding.model_package_identity();
  state->package_key = binding.package()->capability().capability_id + ":" +
                       binding.package()->capability().source_identity;
  state->payload_count = 1;
  state->logical_n = binding.logical_n();
  state->logical_k = binding.logical_k();
  auto &payload = state->payloads[0];
  if (binding.format() == PackedGgufWeightFormat::InternalFourBitPalette) {
    const auto palette = binding.four_bit_import_owner();
    const auto bytes = palette->bytes();
    const auto &layout = palette->plan().layout;
    payload.owner = std::shared_ptr<const void>(palette, palette.get());
    payload.palette_owner = palette;
    payload.data = reinterpret_cast<const std::byte *>(bytes.data());
    payload.bytes = bytes.size();
    payload.storage_identity = palette.get();
    payload.tensor_identity = binding.tensor_identity();
    payload.source_offset = 0;
    payload.tensor_name = std::string(binding.tensor_name());
    if (expert_matrix)
      payload.tensor_name +=
          "#expert=" + std::to_string(binding.container_expert_index());
    payload.tensor_role = gguf_role(binding.role());
    payload.container_shape = tensor.logical_shape;
    payload.format = QuantizedVulkanPhysicalFormat::InternalFourBitPalette;
    payload.role = QuantizedVulkanPayloadRole::PackedWeight;
    payload.block_values = layout.group_width;
    payload.encoded_block_bytes = layout.group_width / 2;
    payload.blocks_per_row = layout.groups_per_row;
    payload.row_stride_bytes = checked_multiply(
        layout.groups_per_row, layout.group_width / 2,
        "common palette Vulkan index row overflows");
    payload.first_row = binding.four_bit_first_row();
    payload.representation_revision = 1;
    validate_source(*state);
    return QuantizedVulkanSourceAuthority(std::move(state));
  }
  payload.owner = binding.package()->bytes(tensor).owner();
  payload.data = reinterpret_cast<const std::byte *>(binding.payload_data());
  payload.bytes = binding.payload_bytes();
  payload.storage_identity = binding.storage_identity();
  payload.tensor_identity = binding.tensor_identity();
  payload.source_offset = binding.storage_offset();
  payload.tensor_name = std::string(binding.tensor_name());
  if (expert_matrix)
    payload.tensor_name +=
        "#expert=" + std::to_string(binding.container_expert_index());
  payload.tensor_role = gguf_role(binding.role());
  payload.container_shape = tensor.logical_shape;
  payload.format = gguf_format(binding.format());
  payload.role = QuantizedVulkanPayloadRole::PackedWeight;
  payload.block_values = binding.block_values();
  payload.encoded_block_bytes = binding.encoded_block_bytes();
  payload.blocks_per_row = binding.blocks_per_row();
  payload.row_stride_bytes = binding.physical_row_bytes();
  validate_source(*state);
  return QuantizedVulkanSourceAuthority(std::move(state));
}

// Preserve scalar representation through the same upload/cache owner as block
// weights. The source binding supplies lifetime, exact bytes and dimensions;
// role labels cannot replace those facts or merge different physical ranges.
QuantizedVulkanSourceAuthority make_quantized_vulkan_scalar_source_authority(
    const TransformerWeightParameter &binding, std::string_view tensor_name,
    std::string_view tensor_role) {
  require(!binding.is_packed() && !tensor_name.empty() && !tensor_role.empty(),
          "retained scalar Vulkan source binding is invalid");
  auto state = std::make_shared<QuantizedVulkanSourceAuthority::State>();
  state->payload_count = 1;
  state->logical_n = binding.logical_n();
  state->logical_k = binding.logical_k();
  auto &payload = state->payloads[0];
  if (binding.is_bf16()) {
    const auto &source = binding.bf16_binding();
    payload.owner = source.owner();
    payload.data = reinterpret_cast<const std::byte *>(source.payload_data());
    payload.bytes = source.payload_bytes();
    payload.storage_identity = source.owner().get();
    payload.tensor_identity = source.payload_data();
    payload.format = QuantizedVulkanPhysicalFormat::RetainedBf16;
  } else {
    const auto &source = binding.tensor();
    require(source.is_valid() && source.desc().dtype == TensorDType::Float32 &&
                source.storage()->place().is_cpu(),
            "retained scalar Vulkan source must be a host Float32 matrix");
    payload.owner = source.storage();
    payload.data =
        std::as_const(*source.storage()).host_ptr() + source.offset_bytes();
    payload.bytes = source.desc().byte_size;
    payload.storage_identity = source.storage().get();
    payload.tensor_identity = source.storage().get();
    payload.source_offset = source.offset_bytes();
    payload.format = QuantizedVulkanPhysicalFormat::RetainedFloat32;
  }
  state->package_owner = payload.owner;
  state->package_identity = payload.owner.get();
  state->package_key =
      "retained-scalar:" +
      std::to_string(reinterpret_cast<std::uintptr_t>(state->package_identity));
  payload.tensor_name = tensor_name;
  payload.tensor_role = tensor_role;
  payload.container_shape = {state->logical_k, state->logical_n};
  const auto [block_values, block_bytes] = format_geometry(payload.format);
  payload.block_values = block_values;
  payload.encoded_block_bytes = block_bytes;
  payload.blocks_per_row = state->logical_k;
  payload.row_stride_bytes =
      checked_multiply(state->logical_k, block_bytes,
                       "retained scalar Vulkan row extent overflows");
  validate_source(*state);
  return QuantizedVulkanSourceAuthority(std::move(state));
}

QuantizedVulkanSourceAuthority make_quantized_vulkan_source_authority(
    const Mxfp4WeightBinding &binding) {
  const auto &blocks = mxfp4_descriptor(binding, true);
  const auto &scales = mxfp4_descriptor(binding, false);
  require(blocks.shape.size() == 4 && scales.shape.size() == 3 &&
              blocks.shape[0] > binding.expert() &&
              scales.shape[0] > binding.expert() &&
              blocks.shape[1] == binding.logical_n() &&
              scales.shape[1] == binding.logical_n() &&
              blocks.shape[2] == binding.blocks_per_row() &&
              scales.shape[2] == binding.blocks_per_row() &&
              blocks.shape[3] == 16,
          "Q3 MXFP4 binding container shape mismatch");
  auto state = std::make_shared<QuantizedVulkanSourceAuthority::State>();
  state->package_owner =
      std::shared_ptr<const void>(binding.package(), binding.package().get());
  state->package_identity = binding.package_identity();
  const auto &capability = binding.package()->capability();
  state->package_key = capability.capability_id + ":" +
                       capability.source_identity + ":" +
                       capability.canonical_inventory_sha256;
  state->pair_key = std::to_string(binding.layer()) + ":" +
                    std::string(binding.projection()) + ":" +
                    std::to_string(binding.expert());
  state->payload_count = 2;
  state->logical_n = binding.logical_n();
  state->logical_k = binding.logical_k();
  auto fill = [&](std::size_t index,
                  const GptOssSafetensorsTensorDescriptor &descriptor,
                  const std::uint8_t *data, std::size_t bytes,
                  const void *range_identity,
                  QuantizedVulkanPhysicalFormat format,
                  QuantizedVulkanPayloadRole role, const char *role_name,
                  std::size_t encoded_bytes) {
    auto &payload = state->payloads[index];
    payload.owner = state->package_owner;
    payload.data = reinterpret_cast<const std::byte *>(data);
    payload.bytes = bytes;
    payload.storage_identity = binding.storage_identity();
    payload.tensor_identity = range_identity;
    payload.source_offset =
        checked_add(checked_size(descriptor.file_offset,
                                 "Q3 MXFP4 tensor file offset overflow"),
                    checked_multiply(binding.expert(), bytes,
                                     "Q3 MXFP4 expert source offset overflow"),
                    "Q3 MXFP4 source offset overflow");
    payload.tensor_name =
        descriptor.name + "#expert=" + std::to_string(binding.expert());
    payload.tensor_role = role_name;
    payload.container_shape = descriptor.shape;
    payload.format = format;
    payload.role = role;
    payload.block_values = 32;
    payload.encoded_block_bytes = encoded_bytes;
    payload.blocks_per_row = binding.blocks_per_row();
    payload.row_stride_bytes =
        checked_multiply(binding.blocks_per_row(), encoded_bytes,
                         "Q3 MXFP4 row stride overflow");
  };
  fill(0, blocks, binding.expert_blocks_data(), binding.expert_blocks_bytes(),
       binding.expert_blocks_identity(),
       QuantizedVulkanPhysicalFormat::Mxfp4E2m1Blocks,
       QuantizedVulkanPayloadRole::Mxfp4Blocks, "mxfp4-blocks", 16);
  fill(1, scales, binding.expert_scales_data(), binding.expert_scales_bytes(),
       binding.expert_scales_identity(),
       QuantizedVulkanPhysicalFormat::Mxfp4E8m0Scales,
       QuantizedVulkanPayloadRole::Mxfp4Scales, "mxfp4-scales", 1);
  validate_source(*state);
  return QuantizedVulkanSourceAuthority(std::move(state));
}

QuantizedVulkanCacheLimits
quantized_vulkan_cache_demand(const QuantizedVulkanSourceAuthority &source) {
  if (!source.state_)
    throw std::invalid_argument("quantized Vulkan source authority is absent");
  return demand_for(*source.state_);
}

// Retain validated source geometry once. Word padding and descriptor shape are
// resolved here so callers cannot use different capacities during allocation.
QuantizedVulkanResidencyPlan::QuantizedVulkanResidencyPlan(
    QuantizedVulkanSourceAuthority source)
    : source_(std::move(source)),
      requirements_(quantized_vulkan_cache_demand(source_)) {
  payloads_.reserve(source_.payload_count());
  for (std::size_t payload = 0; payload < source_.payload_count(); ++payload) {
    const auto extent = derive_quantized_vulkan_padded_extent(
        source_.logical_payload_bytes(payload));
    const auto words = checked::try_narrow<std::int64_t>(extent.physical_bytes /
                                                         sizeof(std::uint32_t));
    if (!words)
      throw std::overflow_error("Vulkan resident payload shape overflows");
    payloads_.push_back(TensorDesc::u32({words.value()}));
  }
}

const QuantizedVulkanSourceAuthority &
QuantizedVulkanResidencyPlan::source() const noexcept {
  return source_;
}
const QuantizedVulkanCacheLimits &
QuantizedVulkanResidencyPlan::requirements() const noexcept {
  return requirements_;
}
std::span<const TensorDesc>
QuantizedVulkanResidencyPlan::payload_descriptors() const noexcept {
  return payloads_;
}

// Only an actual cache miss consumes this planned arena inventory. Returned
// views belong to the caller's shared arena and then the existing upload owner.
std::vector<TensorHandle>
QuantizedVulkanResidencyPlan::allocate(TensorArena &arena,
                                       std::size_t alignment) const {
  std::vector<TensorHandle> destinations;
  destinations.reserve(payloads_.size());
  for (const auto &payload : payloads_)
    destinations.push_back(
        arena.allocate(payload, alignment, "model-resident"));
  return destinations;
}

struct QuantizedVulkanResidentAuthority::Entry {
  QuantizedVulkanSourceAuthority source;
  std::uint32_t pipeline_revision = 0;
  QuantizedVulkanSelectedDeviceSnapshot device;
  std::array<QuantizedVulkanPaddedExtent, 2> extents;
  std::array<std::shared_ptr<TensorStorage>, 2> destinations;
  std::array<std::size_t, 2> destination_offsets{};
  std::array<std::uint64_t, 2> destination_generations{};

  Entry() { live_resident_entries.fetch_add(1, std::memory_order_relaxed); }
  ~Entry() { live_resident_entries.fetch_sub(1, std::memory_order_relaxed); }
};

namespace {

bool same_key(const QuantizedVulkanResidentAuthority::Entry &entry,
              const QuantizedVulkanSourceAuthority &source,
              std::uint32_t pipeline_revision,
              const QuantizedVulkanSelectedDeviceSnapshot &device) noexcept {
  return same_quantized_vulkan_resident_payloads(entry.source, source) &&
         entry.pipeline_revision == pipeline_revision && entry.device == device;
}

void add_counter(QuantizedVulkanCacheSnapshot &counter,
                 const QuantizedVulkanCacheLimits &demand) noexcept {
  counter.payloads += demand.payloads;
  counter.descriptors += demand.descriptors;
  counter.transfers += demand.transfers;
  counter.retained_source_bytes += demand.retained_source_bytes;
  counter.resident_device_bytes += demand.resident_device_bytes;
  counter.preparing_host_upload_bytes += demand.preparing_host_upload_bytes;
  counter.preparing_device_staging_bytes +=
      demand.preparing_device_staging_bytes;
}

void subtract_counter(QuantizedVulkanCacheSnapshot &counter,
                      const QuantizedVulkanCacheLimits &demand) noexcept {
  counter.payloads -= demand.payloads;
  counter.descriptors -= demand.descriptors;
  counter.transfers -= demand.transfers;
  counter.retained_source_bytes -= demand.retained_source_bytes;
  counter.resident_device_bytes -= demand.resident_device_bytes;
  counter.preparing_host_upload_bytes -= demand.preparing_host_upload_bytes;
  counter.preparing_device_staging_bytes -=
      demand.preparing_device_staging_bytes;
}

} // namespace

struct QuantizedVulkanImmutableCache::State {
  enum class SlotState { Empty, Preparing, Published };
  struct Slot {
    SlotState state = SlotState::Empty;
    std::uint64_t generation = 0;
    QuantizedVulkanSourceAuthority source;
    std::uint32_t pipeline_revision = 0;
    QuantizedVulkanCacheLimits demand;
    std::size_t transfer_count = 0;
    std::array<PreparedVulkanTransferCancellation, 2> cancellation;
    std::shared_ptr<const QuantizedVulkanResidentAuthority::Entry> entry;
  };

  struct Reservation {
    bool hit = false;
    std::size_t slot = 0;
    std::uint64_t generation = 0;
    std::uint64_t first_operation = 0;
    std::shared_ptr<const QuantizedVulkanResidentAuthority::Entry> entry;
  };

  explicit State(std::shared_ptr<VulkanRuntime> value,
                 QuantizedVulkanCacheLimits configured)
      : runtime(std::move(value)),
        device(selected_quantized_vulkan_device(*runtime)), limits(configured),
        slots(limits.slots) {}

  std::shared_ptr<VulkanRuntime> runtime;
  QuantizedVulkanSelectedDeviceSnapshot device;
  QuantizedVulkanCacheLimits limits;
  mutable std::mutex mutex;
  bool accepting = true;
  std::uint64_t next_operation = 1;
  std::vector<Slot> slots;
  QuantizedVulkanCacheSnapshot counters{true};

  static bool fits(std::size_t used, std::size_t demand,
                   std::size_t limit) noexcept {
    return used <= limit && demand <= limit - used;
  }

  bool fits_all(const QuantizedVulkanCacheLimits &demand) const noexcept {
    return fits(counters.reserved_slots + counters.published_slots, 1,
                limits.slots) &&
           fits(counters.payloads, demand.payloads, limits.payloads) &&
           fits(counters.descriptors, demand.descriptors, limits.descriptors) &&
           fits(counters.transfers, demand.transfers, limits.transfers) &&
           fits(counters.retained_source_bytes, demand.retained_source_bytes,
                limits.retained_source_bytes) &&
           fits(counters.resident_device_bytes, demand.resident_device_bytes,
                limits.resident_device_bytes) &&
           fits(counters.preparing_host_upload_bytes,
                demand.preparing_host_upload_bytes,
                limits.preparing_host_upload_bytes) &&
           fits(counters.preparing_device_staging_bytes,
                demand.preparing_device_staging_bytes,
                limits.preparing_device_staging_bytes);
  }

  Reservation reserve(QuantizedVulkanSourceAuthority source,
                      std::uint32_t pipeline_revision,
                      const QuantizedVulkanCacheLimits &demand) {
    std::lock_guard lock(mutex);
    if (!accepting)
      throw std::invalid_argument("quantized Vulkan cache is stopped");
    for (const auto &slot : slots) {
      if (slot.state == SlotState::Empty ||
          !same_quantized_vulkan_resident_payloads(slot.source, source) ||
          slot.pipeline_revision != pipeline_revision)
        continue;
      if (slot.state == SlotState::Published && slot.entry)
        return {true, 0, 0, 0, slot.entry};
      throw std::invalid_argument(
          "quantized Vulkan cache key is already preparing");
    }
    if (!fits_all(demand))
      throw std::length_error("quantized Vulkan cache capacity exceeded");
    const auto found =
        std::find_if(slots.begin(), slots.end(), [](const auto &slot) {
          return slot.state == SlotState::Empty;
        });
    if (found == slots.end())
      throw std::length_error("quantized Vulkan cache slot is unavailable");
    if (found->generation == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error(
          "quantized Vulkan cache slot generation overflow");
    if (demand.transfers >
        std::numeric_limits<std::uint64_t>::max() - next_operation)
      throw std::overflow_error(
          "quantized Vulkan upload operation identity overflow");
    const auto operation = next_operation;
    next_operation += demand.transfers;
    ++found->generation;
    found->state = SlotState::Preparing;
    found->source = std::move(source);
    found->pipeline_revision = pipeline_revision;
    found->demand = demand;
    ++counters.reserved_slots;
    add_counter(counters, demand);
    return {false,
            static_cast<std::size_t>(&*found - slots.data()),
            found->generation,
            operation,
            {}};
  }

  bool attach(std::size_t index, std::uint64_t generation,
              const std::array<PreparedVulkanTransferCancellation, 2> &values,
              std::size_t count) noexcept {
    std::lock_guard lock(mutex);
    if (index >= slots.size())
      representation_invariant_fault();
    auto &slot = slots[index];
    if (slot.state != SlotState::Preparing || slot.generation != generation)
      representation_invariant_fault();
    slot.cancellation = values;
    slot.transfer_count = count;
    if (accepting)
      return true;
    for (std::size_t i = 0; i < count; ++i)
      slot.cancellation[i].request_cancel();
    return false;
  }

  void release(std::size_t index, std::uint64_t generation) noexcept {
    std::lock_guard lock(mutex);
    if (index >= slots.size())
      representation_invariant_fault();
    auto &slot = slots[index];
    if (slot.state != SlotState::Preparing || slot.generation != generation)
      return;
    --counters.reserved_slots;
    subtract_counter(counters, slot.demand);
    const auto retained_generation = slot.generation;
    slot = Slot{};
    slot.generation = retained_generation;
  }

  bool publish(std::size_t index, std::uint64_t generation,
               std::shared_ptr<const QuantizedVulkanResidentAuthority::Entry>
                   entry) noexcept {
    std::lock_guard lock(mutex);
    if (index >= slots.size())
      representation_invariant_fault();
    auto &slot = slots[index];
    if (slot.state != SlotState::Preparing || slot.generation != generation)
      return false;
    if (!accepting) {
      --counters.reserved_slots;
      subtract_counter(counters, slot.demand);
      const auto retained_generation = slot.generation;
      slot = Slot{};
      slot.generation = retained_generation;
      return false;
    }
    --counters.reserved_slots;
    ++counters.published_slots;
    counters.transfers -= slot.demand.transfers;
    counters.preparing_host_upload_bytes -=
        slot.demand.preparing_host_upload_bytes;
    counters.preparing_device_staging_bytes -=
        slot.demand.preparing_device_staging_bytes;
    slot.demand.transfers = 0;
    slot.demand.preparing_host_upload_bytes = 0;
    slot.demand.preparing_device_staging_bytes = 0;
    slot.state = SlotState::Published;
    slot.transfer_count = 0;
    slot.cancellation = {};
    slot.entry = std::move(entry);
    return true;
  }

  std::optional<QuantizedVulkanResidentAuthority>
  lookup(const QuantizedVulkanSourceAuthority &source,
         std::uint32_t pipeline_revision) const {
    std::lock_guard lock(mutex);
    if (!accepting || !source.state_)
      return std::nullopt;
    for (const auto &slot : slots)
      if (slot.state == SlotState::Published && slot.entry &&
          same_key(*slot.entry, source, pipeline_revision, device))
        return QuantizedVulkanResidentAuthority(slot.entry);
    return std::nullopt;
  }

  QuantizedVulkanCacheSnapshot snapshot() const noexcept {
    std::lock_guard lock(mutex);
    auto result = counters;
    result.accepting = accepting;
    return result;
  }

  void shutdown() noexcept {
    std::lock_guard lock(mutex);
    if (!accepting)
      return;
    accepting = false;
    counters.accepting = false;
    for (auto &slot : slots) {
      if (slot.state == SlotState::Preparing) {
        for (std::size_t index = 0; index < slot.transfer_count; ++index)
          slot.cancellation[index].request_cancel();
      } else if (slot.state == SlotState::Published) {
        --counters.published_slots;
        subtract_counter(counters, slot.demand);
        const auto retained_generation = slot.generation;
        slot = Slot{};
        slot.generation = retained_generation;
      }
    }
  }
};

struct PreparedQuantizedVulkanRepresentation::Impl {
  std::shared_ptr<QuantizedVulkanImmutableCache::State> state;
  std::size_t slot = 0;
  std::uint64_t generation = 0;
  std::size_t transfer_count = 0;
  std::array<PreparedVulkanTransfer, 2> transfers;
  std::array<std::shared_ptr<TensorStorage>, 2> uploads;
  std::shared_ptr<const QuantizedVulkanResidentAuthority::Entry> entry;
  bool settled = false;

  Impl() { live_prepared_uploads.fetch_add(1, std::memory_order_relaxed); }
  ~Impl() { live_prepared_uploads.fetch_sub(1, std::memory_order_relaxed); }
};

QuantizedVulkanResidentAuthority::QuantizedVulkanResidentAuthority(
    std::shared_ptr<const Entry> entry) noexcept
    : entry_(std::move(entry)) {}

QuantizedVulkanResidentAuthority::operator bool() const noexcept {
  return static_cast<bool>(entry_);
}

std::size_t QuantizedVulkanResidentAuthority::payload_count() const noexcept {
  return entry_ ? entry_->source.payload_count() : 0;
}

const std::string &
QuantizedVulkanResidentAuthority::package_identity() const noexcept {
  static const std::string empty;
  return entry_ ? entry_->source.package_identity() : empty;
}

const std::string &
QuantizedVulkanResidentAuthority::pair_identity() const noexcept {
  static const std::string empty;
  return entry_ ? entry_->source.pair_identity() : empty;
}

const VulkanDeviceBuffer &
QuantizedVulkanResidentAuthority::device_buffer(std::size_t payload) const {
  if (!entry_ || payload >= entry_->source.payload_count())
    throw std::out_of_range("quantized Vulkan resident payload index");
  return entry_->destinations[payload]->vulkan_buffer();
}

std::size_t QuantizedVulkanResidentAuthority::destination_offset(
    std::size_t payload) const {
  if (!entry_ || payload >= entry_->source.payload_count())
    throw std::out_of_range("quantized Vulkan resident payload index");
  return entry_->destination_offsets[payload];
}

std::size_t QuantizedVulkanResidentAuthority::logical_payload_bytes(
    std::size_t payload) const {
  if (!entry_ || payload >= entry_->source.payload_count())
    throw std::out_of_range("quantized Vulkan resident payload index");
  return entry_->extents[payload].logical_bytes;
}

std::size_t QuantizedVulkanResidentAuthority::physical_payload_bytes(
    std::size_t payload) const {
  if (!entry_ || payload >= entry_->source.payload_count())
    throw std::out_of_range("quantized Vulkan resident payload index");
  return entry_->extents[payload].physical_bytes;
}

std::uint64_t QuantizedVulkanResidentAuthority::destination_generation(
    std::size_t payload) const {
  if (!entry_ || payload >= entry_->source.payload_count())
    throw std::out_of_range("quantized Vulkan resident payload index");
  return entry_->destination_generations[payload];
}

std::uint32_t
QuantizedVulkanResidentAuthority::pipeline_semantic_revision() const noexcept {
  return entry_ ? entry_->pipeline_revision : 0;
}

bool QuantizedVulkanResidentAuthority::authenticates(
    const QuantizedVulkanSourceAuthority &source,
    std::uint32_t pipeline_semantic_revision,
    const VulkanRuntime &runtime) const noexcept {
  return entry_ && source &&
         same_key(*entry_, source, pipeline_semantic_revision,
                  selected_quantized_vulkan_device(runtime));
}

PreparedQuantizedVulkanRepresentation::
    PreparedQuantizedVulkanRepresentation() noexcept = default;

PreparedQuantizedVulkanRepresentation::PreparedQuantizedVulkanRepresentation(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

PreparedQuantizedVulkanRepresentation::PreparedQuantizedVulkanRepresentation(
    PreparedQuantizedVulkanRepresentation &&) noexcept = default;

PreparedQuantizedVulkanRepresentation &
PreparedQuantizedVulkanRepresentation::operator=(
    PreparedQuantizedVulkanRepresentation &&other) noexcept {
  if (this != &other) {
    this->~PreparedQuantizedVulkanRepresentation();
    new (this) PreparedQuantizedVulkanRepresentation(std::move(other));
  }
  return *this;
}

PreparedQuantizedVulkanRepresentation::
    ~PreparedQuantizedVulkanRepresentation() {
  if (!impl_ || impl_->settled)
    return;
  for (std::size_t index = 0; index < impl_->transfer_count; ++index)
    impl_->transfers[index].request_cancel();
  impl_->state->release(impl_->slot, impl_->generation);
}

PreparedQuantizedVulkanRepresentation::operator bool() const noexcept {
  return impl_ && !impl_->settled;
}

void PreparedQuantizedVulkanRepresentation::request_cancel() noexcept {
  if (!impl_ || impl_->settled)
    return;
  for (std::size_t index = 0; index < impl_->transfer_count; ++index)
    impl_->transfers[index].request_cancel();
}

std::size_t
PreparedQuantizedVulkanRepresentation::transfer_count() const noexcept {
  return impl_ && !impl_->settled ? impl_->transfer_count : 0;
}

void PreparedQuantizedVulkanRepresentation::append_unsubmitted_transfers(
    std::vector<PreparedVulkanTransfer *> &transfers) noexcept {
  if (!impl_ || impl_->settled ||
      transfers.capacity() - transfers.size() < impl_->transfer_count)
    representation_invariant_fault();
  for (std::size_t index = 0; index < impl_->transfer_count; ++index) {
    if (impl_->transfers[index].state() !=
        PreparedVulkanTransferState::Unsubmitted)
      representation_invariant_fault();
    transfers.push_back(&impl_->transfers[index]);
  }
}

QuantizedVulkanUploadOutcome
PreparedQuantizedVulkanRepresentation::publish_completed(
    QuantizedVulkanResidentAuthority &result) noexcept {
  if (!impl_ || impl_->settled || result)
    representation_invariant_fault();
  for (std::size_t index = 0; index < impl_->transfer_count; ++index) {
    if (impl_->transfers[index].state() !=
        PreparedVulkanTransferState::Completed)
      representation_invariant_fault();
    auto completion = impl_->transfers[index].take_completion();
    completion.acknowledge();
  }
  // Staging buffers and padded upload copies are preparation-only authority.
  // Release them before resident publication and transient-capacity release.
  impl_->transfers = {};
  impl_->uploads = {};
  if (!impl_->state->publish(impl_->slot, impl_->generation, impl_->entry)) {
    impl_->settled = true;
    return QuantizedVulkanUploadOutcome::Stopped;
  }
  result = QuantizedVulkanResidentAuthority(impl_->entry);
  impl_->settled = true;
  return QuantizedVulkanUploadOutcome::Published;
}

QuantizedVulkanUploadOutcome
PreparedQuantizedVulkanRepresentation::execute_and_publish(
    QuantizedVulkanResidentAuthority &result) noexcept {
  if (!impl_ || impl_->settled || result)
    representation_invariant_fault();
  for (std::size_t index = 0; index < impl_->transfer_count; ++index) {
    if (impl_->transfers[index].execute() ==
        PreparedVulkanTransferOutcome::Cancelled) {
      for (std::size_t remaining = index + 1; remaining < impl_->transfer_count;
           ++remaining)
        impl_->transfers[remaining].request_cancel();
      impl_->state->release(impl_->slot, impl_->generation);
      impl_->settled = true;
      return QuantizedVulkanUploadOutcome::Cancelled;
    }
  }
  return publish_completed(result);
}

QuantizedVulkanImmutableCache::QuantizedVulkanImmutableCache(
    std::shared_ptr<VulkanRuntime> runtime, QuantizedVulkanCacheLimits limits) {
  require(runtime && limits.slots != 0 && limits.payloads != 0 &&
              limits.descriptors != 0 && limits.transfers != 0 &&
              limits.retained_source_bytes != 0 &&
              limits.resident_device_bytes != 0 &&
              limits.preparing_host_upload_bytes != 0 &&
              limits.preparing_device_staging_bytes != 0,
          "invalid quantized Vulkan cache limits");
  state_ = std::make_shared<State>(std::move(runtime), limits);
}

QuantizedVulkanImmutableCache::~QuantizedVulkanImmutableCache() { shutdown(); }

PreparedQuantizedVulkanRepresentation
QuantizedVulkanImmutableCache::prepare_or_lookup(
    QuantizedVulkanSourceAuthority source,
    std::uint32_t pipeline_semantic_revision,
    QuantizedVulkanResidentAuthority &cache_hit,
    std::span<const TensorHandle> planned_destinations) {
  if (!state_ || !source.state_ || cache_hit || pipeline_semantic_revision == 0)
    throw std::invalid_argument("quantized Vulkan preparation is invalid");
  if (!planned_destinations.empty() &&
      planned_destinations.size() != source.payload_count())
    throw std::invalid_argument(
        "quantized Vulkan planned destination count is invalid");
  validate_source(*source.state_);
  const auto descriptor_count = source.payload_count() == 2 ? 5U : 4U;
  validate_device(state_->device, descriptor_count);
  const auto demand = demand_for(*source.state_);
  for (std::size_t index = 0; index < source.payload_count(); ++index) {
    const auto extent = derive_quantized_vulkan_padded_extent(
        source.logical_payload_bytes(index));
    require(extent.physical_bytes <=
                    state_->device.capability.single_storage_buffer_limit() &&
                extent.physical_bytes <=
                    state_->device.capability.device_local_capacity_bytes,
            "quantized Vulkan payload exceeds device limits");
    checked_u32(source.logical_n(),
                "quantized Vulkan N is not shader-addressable");
    checked_u32(source.logical_k(),
                "quantized Vulkan K is not shader-addressable");
    checked_u32(extent.physical_bytes,
                "quantized Vulkan payload is not shader-addressable");
  }
  auto reservation =
      state_->reserve(std::move(source), pipeline_semantic_revision, demand);
  if (reservation.hit) {
    cache_hit = QuantizedVulkanResidentAuthority(reservation.entry);
    return {};
  }
  try {
    auto entry = std::make_shared<QuantizedVulkanResidentAuthority::Entry>();
    {
      std::lock_guard lock(state_->mutex);
      entry->source = state_->slots[reservation.slot].source;
    }
    entry->pipeline_revision = pipeline_semantic_revision;
    entry->device = state_->device;
    auto prepared =
        std::make_unique<PreparedQuantizedVulkanRepresentation::Impl>();
    prepared->state = state_;
    prepared->slot = reservation.slot;
    prepared->generation = reservation.generation;
    prepared->transfer_count = entry->source.payload_count();
    std::array<PreparedVulkanTransferCancellation, 2> cancellations;
    for (std::size_t index = 0; index < entry->source.payload_count();
         ++index) {
      entry->extents[index] = derive_quantized_vulkan_padded_extent(
          entry->source.logical_payload_bytes(index));
      auto upload = prepare_transfer_upload(
          entry->source.state_->payloads[index], entry->extents[index]);
      std::shared_ptr<TensorStorage> destination;
      std::size_t destination_offset = 0;
      if (planned_destinations.empty()) {
        destination = TensorStorage::make_vulkan(
            state_->runtime->place(), TensorMemoryKind::GpuDeviceLocal,
            state_->runtime->create_buffer(
                entry->extents[index].physical_bytes,
                vk::BufferUsageFlagBits::eStorageBuffer |
                    vk::BufferUsageFlagBits::eTransferDst,
                vk::MemoryPropertyFlagBits::eDeviceLocal));
      } else {
        const auto &planned = planned_destinations[index];
        if (!planned.is_valid() ||
            planned.desc().dtype != TensorDType::UInt32 ||
            planned.desc().byte_size != entry->extents[index].physical_bytes ||
            planned.accessible_size_bytes() !=
                entry->extents[index].physical_bytes ||
            !planned.storage()->is_vulkan_storage() ||
            planned.place() != state_->runtime->place() ||
            planned.memory_kind() != TensorMemoryKind::GpuDeviceLocal)
          throw std::invalid_argument(
              "quantized Vulkan planned destination is invalid");
        destination = planned.storage();
        destination_offset = planned.offset_bytes();
      }
      const auto required_usage = vk::BufferUsageFlagBits::eStorageBuffer |
                                  vk::BufferUsageFlagBits::eTransferDst;
      require(has_all(destination->vulkan_buffer().usage(), required_usage),
              "quantized Vulkan destination usage is invalid");
      // Transfer handles address their TensorStorage view. Descriptor slices
      // address the full Vulkan buffer and include the view's physical base.
      const auto buffer_offset = checked_add(
          destination->vulkan_base_offset_bytes(), destination_offset,
          "quantized Vulkan destination offset overflows");
      if (buffer_offset % state_->device.capability
                              .min_storage_buffer_offset_alignment != 0)
        throw std::invalid_argument(
            "quantized Vulkan planned destination is misaligned");
      entry->destinations[index] = destination;
      entry->destination_offsets[index] = buffer_offset;
      entry->destination_generations[index] = reservation.generation;
      prepared->uploads[index] = upload;
      const auto words = entry->extents[index].physical_bytes / 4;
      TensorHandle source_handle(
          TensorDesc::u32({static_cast<std::int64_t>(words)}), upload);
      TensorHandle destination_handle(
          TensorDesc::u32({static_cast<std::int64_t>(words)}), destination,
          destination_offset, entry->extents[index].physical_bytes);
      PreparedVulkanTransferRequest request;
      request.bridge.contract = h2d_contract(*destination);
      request.bridge.source = make_exact_physical_storage_range(
          source_handle, 0, entry->extents[index].physical_bytes);
      request.bridge.destination = make_exact_physical_storage_range(
          destination_handle, 0, entry->extents[index].physical_bytes);
      request.source_storage = upload;
      request.destination_storage = destination;
      request.semantic_identity = pipeline_semantic_revision;
      request.operation_identity = reservation.first_operation + index;
      prepared->transfers[index] =
          PreparedVulkanTransfer::prepare(std::move(request));
      cancellations[index] =
          prepared->transfers[index].cancellation_authority();
    }
    prepared->entry = std::move(entry);
    (void)state_->attach(reservation.slot, reservation.generation,
                         cancellations, prepared->transfer_count);
    return PreparedQuantizedVulkanRepresentation(std::move(prepared));
  } catch (...) {
    state_->release(reservation.slot, reservation.generation);
    throw;
  }
}

std::optional<QuantizedVulkanResidentAuthority>
QuantizedVulkanImmutableCache::lookup(
    const QuantizedVulkanSourceAuthority &source,
    std::uint32_t pipeline_semantic_revision) const {
  if (!state_ || !source.state_ || pipeline_semantic_revision == 0)
    return std::nullopt;
  validate_source(*source.state_);
  return state_->lookup(source, pipeline_semantic_revision);
}

QuantizedVulkanCacheSnapshot
QuantizedVulkanImmutableCache::snapshot() const noexcept {
  return state_ ? state_->snapshot() : QuantizedVulkanCacheSnapshot{};
}

void QuantizedVulkanImmutableCache::shutdown() noexcept {
  if (state_)
    state_->shutdown();
}

QuantizedVulkanLiveOwnership quantized_vulkan_live_ownership() noexcept {
  return {live_prepared_uploads.load(std::memory_order_relaxed),
          live_resident_entries.load(std::memory_order_relaxed)};
}

} // namespace vulformer

#endif
