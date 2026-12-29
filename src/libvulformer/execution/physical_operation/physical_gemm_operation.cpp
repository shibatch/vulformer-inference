#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "core/process_fatal.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace vulformer {

ExactPhysicalGemmCompletionRoute::ExactPhysicalGemmCompletionRoute(
    ServingOperation expected)
    : expected_(std::move(expected)) {}
void ExactPhysicalGemmCompletionRoute::deliver(
    const PhysicalGemmCompletion &completion) noexcept {
  if (delivered_ || completion.request != expected_.request ||
      completion.job != expected_.job ||
      completion.unit != expected_.unit_identity ||
      completion.operation != expected_.operation ||
      completion.request_epoch != expected_.request_epoch)
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  delivered_ = true;
}

std::size_t physical_gemm_dtype_size(PhysicalGemmDType dtype) {
  switch (dtype) {
  case PhysicalGemmDType::Float32:
    return sizeof(float);
  case PhysicalGemmDType::Float16:
  case PhysicalGemmDType::BFloat16:
    return sizeof(std::uint16_t);
  case PhysicalGemmDType::PackedBytes:
    return 1;
  }
  throw std::invalid_argument("invalid physical GEMM dtype");
}

PhysicalGemmDType physical_gemm_activation_dtype(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::Float32:
    return PhysicalGemmDType::Float32;
  case TensorDType::Float16:
    return PhysicalGemmDType::Float16;
  case TensorDType::BFloat16:
    return PhysicalGemmDType::BFloat16;
  case TensorDType::UInt32:
    break;
  }
  throw std::invalid_argument("invalid physical GEMM activation dtype");
}
namespace {

static_assert(
    std::is_nothrow_move_constructible_v<PhysicalGemmCompatibilityKey>);
static_assert(
    std::is_nothrow_move_constructible_v<std::vector<PhysicalGemmClaimMember>>);
static_assert(std::is_nothrow_move_constructible_v<PhysicalGemmOperation>);
static_assert(std::is_nothrow_move_assignable_v<PhysicalGemmOperation>);
static_assert(std::is_nothrow_move_constructible_v<PhysicalGemmClaimMember>);

std::size_t checked_mul(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error("physical GEMM size overflow");
  return result.value();
}

std::size_t checked_add(std::size_t left, std::size_t right) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error("physical GEMM size addition overflow");
  return result.value();
}

auto storage_tuple(const PhysicalStorageRange &range) noexcept {
  return std::tuple(range.storage_identity, range.kind, range.place,
                    range.memory_kind, range.offset_bytes, range.size_bytes,
                    reinterpret_cast<std::uintptr_t>(range.host_data));
}

auto bridge_tuple(const PhysicalBridgeContract &bridge) noexcept {
  return std::tuple(bridge.kind, bridge.source_domain, bridge.source_place,
                    bridge.source_memory, bridge.destination_domain,
                    bridge.destination_place, bridge.destination_memory);
}

auto capability_tuple(const VulkanComputeCapabilitySnapshot &c) noexcept {
  return std::tuple(
      c.api_version, c.compute_queue, c.storage_buffers,
      c.single_storage_buffer_limit(), c.max_per_stage_storage_buffers,
      c.max_descriptor_set_storage_buffers, c.max_workgroup_invocations,
      c.max_workgroup_size_x, c.max_workgroup_size_y, c.max_workgroup_size_z,
      c.max_workgroup_count_x, c.max_workgroup_count_y, c.max_workgroup_count_z,
      c.min_storage_buffer_offset_alignment, c.device_local_memory_type,
      c.host_visible_coherent_memory_type, c.device_local_capacity_bytes);
}

auto resources_tuple(const VulkanOperationResourceRequirements &r) noexcept {
  return std::tuple(r.storage_buffer_descriptors, r.largest_storage_range_bytes,
                    r.requested_device_local_bytes, r.storage_buffer_offset,
                    r.workgroup_invocations, r.workgroup_size_x,
                    r.workgroup_size_y, r.workgroup_size_z, r.workgroup_count_x,
                    r.workgroup_count_y, r.workgroup_count_z);
}

auto key_prefix(const PhysicalGemmCompatibilityKey &key) noexcept {
  return std::tuple(
      key.model_package_identity, key.model_package_storage_identity,
      key.execution_unit, key.semantic, key.domain, key.place,
      key.backend, key.kernel_family, key.kernel_revision, key.input_dtype,
      key.output_dtype, key.weight_dtype, key.auxiliary_weight_dtype,
      key.bias_dtype, key.input_layout, key.output_layout, key.weight_layout,
      key.auxiliary_weight_layout, key.bias_layout, key.k, key.n,
      key.weight_format, key.weight_representation_revision, key.weight_layer,
      key.weight_projection_identity, key.weight_expert,
      key.weight_tensor_identity, key.auxiliary_weight_tensor_identity,
      key.cpu_block32_int16_input,
      std::bit_cast<std::uint32_t>(key.output_scale));
}

std::size_t packed_weight_bytes(PhysicalGemmWeightFormat format, std::size_t k,
                                std::size_t n) {
  std::size_t block_values = 1;
  std::size_t block_bytes = sizeof(float);
  switch (format) {
  case PhysicalGemmWeightFormat::Float32:
    break;
  case PhysicalGemmWeightFormat::RetainedBf16:
    block_values = 1;
    block_bytes = 2;
    break;
  case PhysicalGemmWeightFormat::GgufF16:
    block_values = 1;
    block_bytes = 2;
    break;
  case PhysicalGemmWeightFormat::GgufQ4_0:
    block_values = 32;
    block_bytes = 18;
    break;
  case PhysicalGemmWeightFormat::GgufQ5_0:
    block_values = 32;
    block_bytes = 22;
    break;
  case PhysicalGemmWeightFormat::GgufQ5_1:
    block_values = 32;
    block_bytes = 24;
    break;
  case PhysicalGemmWeightFormat::GgufQ8_0:
    block_values = 32;
    block_bytes = 34;
    break;
  case PhysicalGemmWeightFormat::GgufQ4_K:
    block_values = 256;
    block_bytes = 144;
    break;
  case PhysicalGemmWeightFormat::GgufQ5_K:
    block_values = 256;
    block_bytes = 176;
    break;
  case PhysicalGemmWeightFormat::GgufQ3_K:
    block_values = 256;
    block_bytes = 110;
    break;
  case PhysicalGemmWeightFormat::GgufIQ4_NL:
    block_values = 32;
    block_bytes = 18;
    break;
  case PhysicalGemmWeightFormat::GgufIQ4_XS:
    block_values = 256;
    block_bytes = 136;
    break;
  case PhysicalGemmWeightFormat::GgufQ6_K:
    block_values = 256;
    block_bytes = 210;
    break;
  case PhysicalGemmWeightFormat::Mxfp4E2m1E8m0:
    block_values = 32;
    block_bytes = 16;
    break;
  case PhysicalGemmWeightFormat::InternalFourBitPalette:
    throw std::invalid_argument(
        "common palette resident bytes come from its scanned owner plan");
  default:
    throw std::invalid_argument("invalid physical GEMM weight format");
  }
  if (k % block_values != 0)
    throw std::invalid_argument("physical GEMM packed K is not block aligned");
  return checked_mul(checked_mul(k / block_values, block_bytes), n);
}

} // namespace

void PhysicalStorageRange::validate(std::size_t required_bytes) const {
  const auto end = checked::try_add(offset_bytes, size_bytes);
  if (!owner || storage_identity == 0 || required_bytes == 0 ||
      size_bytes != required_bytes || !end)
    throw std::invalid_argument("invalid exact physical storage range");
  if (kind == PhysicalStorageKind::Host) {
    const auto owner_prefix =
        bytes::try_address_range(owner.get(), offset_bytes);
    const auto address_range = bytes::try_address_range(host_data, size_bytes);
    if (!place.is_cpu() || !place.is_local_only() ||
        (memory_kind != PhysicalMemoryKind::HostPageable &&
         memory_kind != PhysicalMemoryKind::HostPinned) ||
        !host_data || !owner_prefix || !address_range ||
        reinterpret_cast<std::uintptr_t>(host_data) !=
            owner_prefix.value().end())
      throw std::invalid_argument("invalid exact host storage range");
  } else if (kind == PhysicalStorageKind::Device) {
    if (!place.is_gpu() || !place.is_local_only() ||
        (memory_kind != PhysicalMemoryKind::DeviceLocal &&
         memory_kind != PhysicalMemoryKind::DeviceHostVisible &&
         memory_kind != PhysicalMemoryKind::DeviceStaging) ||
        host_data)
      throw std::invalid_argument("device storage exposes a host pointer");
  } else {
    throw std::invalid_argument("invalid physical storage kind");
  }
}

bool physical_storage_ranges_overlap(
    const PhysicalStorageRange &left,
    const PhysicalStorageRange &right) noexcept {
  if (left.kind != right.kind)
    return false;
  if (left.kind == PhysicalStorageKind::Host) {
    const auto left_range =
        bytes::try_address_range(left.host_data, left.size_bytes);
    const auto right_range =
        bytes::try_address_range(right.host_data, right.size_bytes);
    if (!left_range || !right_range)
      ::vulformer::process_fatal_invariant("physical gemm operation invariant");
    return bytes::ranges_overlap(left_range.value(), right_range.value());
  }
  if (left.kind != PhysicalStorageKind::Device || left.owner != right.owner ||
      left.place != right.place || left.memory_kind != right.memory_kind ||
      left.storage_identity != right.storage_identity)
    return false;
  const auto left_range =
      bytes::try_size_byte_range(left.offset_bytes, left.size_bytes);
  const auto right_range =
      bytes::try_size_byte_range(right.offset_bytes, right.size_bytes);
  if (!left_range || !right_range)
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  return bytes::ranges_overlap(left_range.value(), right_range.value());
}

bool PhysicalStorageRange::operator==(
    const PhysicalStorageRange &other) const noexcept {
  return owner == other.owner && host_data == other.host_data &&
         storage_identity == other.storage_identity &&
         offset_bytes == other.offset_bytes && size_bytes == other.size_bytes &&
         kind == other.kind && place == other.place &&
         memory_kind == other.memory_kind;
}

void PhysicalBridgeContract::validate(ServingExecutionDomain operation_domain,
                                      const Place &operation_place,
                                      bool is_input) const {
  validate_serving_execution_domain(source_domain);
  validate_serving_execution_domain(destination_domain);
  source_place.validate();
  destination_place.validate();
  if (kind == PhysicalBridgeKind::Unsupported)
    throw std::invalid_argument("unsupported physical bridge contract");
  const auto host_memory = [](PhysicalMemoryKind memory) {
    return memory == PhysicalMemoryKind::HostPageable ||
           memory == PhysicalMemoryKind::HostPinned;
  };
  const auto device_memory = [](PhysicalMemoryKind memory) {
    return memory == PhysicalMemoryKind::DeviceLocal ||
           memory == PhysicalMemoryKind::DeviceHostVisible ||
           memory == PhysicalMemoryKind::DeviceStaging;
  };
  if (kind == PhysicalBridgeKind::Resident) {
    if (source_domain != operation_domain ||
        destination_domain != operation_domain ||
        source_place != operation_place ||
        destination_place != operation_place ||
        source_memory != destination_memory ||
        (operation_domain == ServingExecutionDomain::Cpu
             ? !host_memory(source_memory)
             : !device_memory(source_memory)))
      throw std::invalid_argument("resident physical bridge is not resident");
    return;
  }
  if (operation_domain != ServingExecutionDomain::Device ||
      !operation_place.is_gpu())
    throw std::invalid_argument(
        "physical transfer bridge requires Device work");
  if (is_input) {
    if ((kind != PhysicalBridgeKind::HostToDevice &&
         kind != PhysicalBridgeKind::HostStaged) ||
        source_domain != ServingExecutionDomain::Cpu ||
        !source_place.is_cpu() || !host_memory(source_memory) ||
        destination_domain != ServingExecutionDomain::Device ||
        destination_place != operation_place ||
        !device_memory(destination_memory) ||
        (kind == PhysicalBridgeKind::HostStaged &&
         destination_memory != PhysicalMemoryKind::DeviceStaging))
      throw std::invalid_argument("invalid input physical bridge");
  } else if ((kind != PhysicalBridgeKind::DeviceToHost &&
              kind != PhysicalBridgeKind::HostStaged) ||
             source_domain != ServingExecutionDomain::Device ||
             source_place != operation_place || !device_memory(source_memory) ||
             destination_domain != ServingExecutionDomain::Cpu ||
             !destination_place.is_cpu() || !host_memory(destination_memory) ||
             (kind == PhysicalBridgeKind::HostStaged &&
              source_memory != PhysicalMemoryKind::DeviceStaging)) {
    throw std::invalid_argument("invalid output physical bridge");
  }
}

bool PhysicalBridgeContract::operator==(
    const PhysicalBridgeContract &other) const noexcept {
  return bridge_tuple(*this) == bridge_tuple(other);
}
bool PhysicalBridgeContract::operator<(
    const PhysicalBridgeContract &other) const noexcept {
  return bridge_tuple(*this) < bridge_tuple(other);
}

void PhysicalBridgeTransfer::validate(std::size_t required_bytes,
                                      ServingExecutionDomain operation_domain,
                                      const Place &operation_place,
                                      bool is_input) const {
  contract.validate(operation_domain, operation_place, is_input);
  if (contract.kind == PhysicalBridgeKind::Resident)
    throw std::invalid_argument("resident storage has no transfer metadata");
  source.validate(required_bytes);
  destination.validate(required_bytes);
  if (source.place != contract.source_place ||
      source.memory_kind != contract.source_memory ||
      destination.place != contract.destination_place ||
      destination.memory_kind != contract.destination_memory)
    throw std::invalid_argument(
        "physical bridge storage does not match metadata");
}

bool PhysicalStorageRange::operator<(
    const PhysicalStorageRange &other) const noexcept {
  if (storage_tuple(*this) != storage_tuple(other))
    return storage_tuple(*this) < storage_tuple(other);
  return std::less<const void *>{}(owner.get(), other.owner.get());
}

void PhysicalGemmCompatibilityKey::validate() const {
  if (model_package_identity == 0 || prepared_semantic_identity == 0 ||
      k == 0 || n == 0 || n_split_alignment == 0 || target_n_job_width == 0 ||
      max_n_jobs == 0 || !std::isfinite(output_scale))
    throw std::invalid_argument("invalid physical GEMM compatibility key");
  validate_serving_execution_domain(domain);
  switch (semantic) {
  case PhysicalGemmSemantic::Embedding:
  case PhysicalGemmSemantic::AttentionProjection:
  case PhysicalGemmSemantic::FfnProjection:
  case PhysicalGemmSemantic::FinalProjection:
    break;
  default:
    throw std::invalid_argument("invalid physical GEMM semantic");
  }
  const auto activation_dtype = [](PhysicalGemmDType dtype) {
    return dtype == PhysicalGemmDType::Float32 ||
           dtype == PhysicalGemmDType::Float16 ||
           dtype == PhysicalGemmDType::BFloat16;
  };
  if (!activation_dtype(input_dtype) || !activation_dtype(output_dtype) ||
      (domain == ServingExecutionDomain::Device && output_scale != 1.0f) ||
      input_layout != PhysicalGemmDenseLayout::RowMajor ||
      output_layout != PhysicalGemmDenseLayout::RowMajor)
    throw std::invalid_argument("unsupported physical GEMM dtype or layout");
  input_bridge.validate(domain, place, true);
  output_bridge.validate(domain, place, false);
  place.validate();
  if ((domain == ServingExecutionDomain::Cpu &&
       (backend != GemmBackendKind::Cpu || !place.is_cpu() ||
        !place.is_local_only() || weight.kind != PhysicalStorageKind::Host ||
        (auxiliary_weight &&
         auxiliary_weight->kind != PhysicalStorageKind::Host) ||
        (bias && bias->kind != PhysicalStorageKind::Host))) ||
      (domain == ServingExecutionDomain::Device &&
       (backend != GemmBackendKind::Vulkan || !place.is_gpu() ||
        !place.is_local_only() || weight.kind != PhysicalStorageKind::Device ||
        (auxiliary_weight &&
         auxiliary_weight->kind != PhysicalStorageKind::Device) ||
        (bias && bias->kind != PhysicalStorageKind::Device))))
    throw std::invalid_argument("physical GEMM domain/place/backend mismatch");
  if (cpu_block32_int16_input && domain != ServingExecutionDomain::Cpu)
    throw std::invalid_argument(
        "CPU converted input requires CPU physical execution");
  const bool float_weight = weight_format == PhysicalGemmWeightFormat::Float32;
  if ((float_weight && (weight_dtype != PhysicalGemmDType::Float32 ||
                        weight_layout != PhysicalGemmDenseLayout::RowMajor)) ||
      (!float_weight &&
       (weight_dtype != PhysicalGemmDType::PackedBytes ||
        weight_layout != PhysicalGemmDenseLayout::PackedRows)) ||
      bias_dtype != PhysicalGemmDType::Float32 ||
      bias_layout != PhysicalGemmDenseLayout::Vector ||
      auxiliary_weight_dtype != PhysicalGemmDType::PackedBytes ||
      auxiliary_weight_layout != PhysicalGemmDenseLayout::Vector)
    throw std::invalid_argument(
        "physical GEMM representation contract mismatch");
  const auto expected_kernel =
      domain == ServingExecutionDomain::Device
          ? weight_format == PhysicalGemmWeightFormat::Float32
                ? PhysicalGemmKernelFamily::VulkanFloat32
            : weight_format == PhysicalGemmWeightFormat::RetainedBf16
                ? PhysicalGemmKernelFamily::VulkanBf16
                : PhysicalGemmKernelFamily::CpuGgufQuantized
      : weight_format == PhysicalGemmWeightFormat::Float32
          ? PhysicalGemmKernelFamily::CpuFloat32
      : weight_format == PhysicalGemmWeightFormat::RetainedBf16
          ? PhysicalGemmKernelFamily::CpuBf16
      : weight_format == PhysicalGemmWeightFormat::Mxfp4E2m1E8m0
          ? PhysicalGemmKernelFamily::CpuMxfp4
          : PhysicalGemmKernelFamily::CpuGgufQuantized;
  if (kernel_family != expected_kernel || kernel_revision != 1)
    throw std::invalid_argument("physical GEMM kernel contract mismatch");
  if (domain == ServingExecutionDomain::Device) {
    if (!float_weight &&
        weight_format != PhysicalGemmWeightFormat::RetainedBf16)
      throw std::invalid_argument(
          "packed Vulkan physical GEMM kernel is not implemented");
    if (!vulkan_capability || !vulkan_resources)
      throw std::invalid_argument("Device physical GEMM lacks Vulkan profile");
    validate_vulkan_operation_resources(*vulkan_capability, *vulkan_resources);
    const std::uint32_t required_descriptors =
        3 + static_cast<std::uint32_t>(auxiliary_weight.has_value()) +
        static_cast<std::uint32_t>(bias.has_value());
    if (vulkan_resources->storage_buffer_descriptors != required_descriptors)
      throw std::invalid_argument(
          "Vulkan descriptor declaration does not match GEMM bindings");
    std::size_t retained_weight_bytes = weight.size_bytes;
    if (auxiliary_weight)
      retained_weight_bytes =
          checked_add(retained_weight_bytes, auxiliary_weight->size_bytes);
    if (bias)
      retained_weight_bytes =
          checked_add(retained_weight_bytes, bias->size_bytes);
    const auto largest_weight_range = std::max(
        {weight.size_bytes,
         auxiliary_weight ? auxiliary_weight->size_bytes : std::size_t{0},
         bias ? bias->size_bytes : std::size_t{0}});
    if (vulkan_resources->largest_storage_range_bytes < largest_weight_range ||
        vulkan_resources->requested_device_local_bytes < retained_weight_bytes)
      throw std::invalid_argument(
          "Vulkan resource declaration omits retained weight storage");
  } else if (vulkan_capability || vulkan_resources) {
    throw std::invalid_argument("CPU physical GEMM carries Vulkan profile");
  }
  if (weight.place != place ||
      (auxiliary_weight && auxiliary_weight->place != place) ||
      (bias && bias->place != place))
    throw std::invalid_argument("physical GEMM weight place mismatch");
  if (weight_format != PhysicalGemmWeightFormat::Float32 &&
      weight_tensor_identity == 0)
    throw std::invalid_argument(
        "packed physical GEMM tensor identity is missing");
  if (weight_format == PhysicalGemmWeightFormat::InternalFourBitPalette) {
    if (domain != ServingExecutionDomain::Cpu ||
        weight.size_bytes == 0 || weight.offset_bytes != 0 ||
        weight_representation_revision != 1)
      throw std::invalid_argument(
          "common palette physical owner is invalid");
    weight.validate(weight.size_bytes); // Exact extent was checked by its owner.
  } else {
    weight.validate(packed_weight_bytes(weight_format, k, n));
  }
  if (weight_format == PhysicalGemmWeightFormat::Mxfp4E2m1E8m0) {
    if (model_package_storage_identity == 0 ||
        weight_representation_revision != 1 ||
        weight_projection_identity == 0 || weight_tensor_identity == 0 ||
        auxiliary_weight_tensor_identity == 0 ||
        auxiliary_weight_tensor_identity == weight_tensor_identity ||
        !auxiliary_weight || k % 32 != 0 ||
        weight.storage_identity != model_package_storage_identity ||
        auxiliary_weight->storage_identity != model_package_storage_identity)
      throw std::invalid_argument(
          "invalid MXFP4 paired physical compatibility");
    auxiliary_weight->validate(checked_mul(checked_mul(k / 32, n), 1));
  } else if (weight_format == PhysicalGemmWeightFormat::InternalFourBitPalette) {
    if (model_package_storage_identity != 0 || weight_layer != 0 ||
        weight_projection_identity != 0 || weight_expert != 0 ||
        auxiliary_weight_tensor_identity != 0 || auxiliary_weight)
      throw std::invalid_argument(
          "common palette physical identity contains unrelated planes");
  } else if (model_package_storage_identity != 0 ||
             weight_representation_revision != 0 || weight_layer != 0 ||
             weight_projection_identity != 0 || weight_expert != 0 ||
             auxiliary_weight_tensor_identity != 0 || auxiliary_weight) {
    throw std::invalid_argument(
        "non-MXFP4 physical compatibility has MXFP4 identity");
  }
  if (bias)
    bias->validate(checked_mul(n, sizeof(float)));
}

bool PhysicalGemmCompatibilityKey::operator==(
    const PhysicalGemmCompatibilityKey &other) const noexcept {
  return key_prefix(*this) == key_prefix(other) && weight == other.weight &&
         auxiliary_weight == other.auxiliary_weight && bias == other.bias &&
         input_bridge == other.input_bridge &&
         output_bridge == other.output_bridge &&
         ((!vulkan_capability && !other.vulkan_capability) ||
          (vulkan_capability && other.vulkan_capability &&
           capability_tuple(*vulkan_capability) ==
               capability_tuple(*other.vulkan_capability))) &&
         vulkan_resources == other.vulkan_resources &&
         n_split_alignment == other.n_split_alignment &&
         target_n_job_width == other.target_n_job_width &&
         max_n_jobs == other.max_n_jobs &&
         prepared_semantic_identity == other.prepared_semantic_identity;
}

bool PhysicalGemmCompatibilityKey::operator<(
    const PhysicalGemmCompatibilityKey &other) const noexcept {
  if (key_prefix(*this) != key_prefix(other))
    return key_prefix(*this) < key_prefix(other);
  if (weight != other.weight)
    return weight < other.weight;
  if (auxiliary_weight != other.auxiliary_weight)
    return auxiliary_weight < other.auxiliary_weight;
  if (bias != other.bias)
    return bias < other.bias;
  if (input_bridge != other.input_bridge)
    return input_bridge < other.input_bridge;
  if (output_bridge != other.output_bridge)
    return output_bridge < other.output_bridge;
  if ((!vulkan_capability) != (!other.vulkan_capability) ||
      (vulkan_capability && other.vulkan_capability &&
       capability_tuple(*vulkan_capability) !=
           capability_tuple(*other.vulkan_capability))) {
    if (!vulkan_capability || !other.vulkan_capability)
      return !vulkan_capability;
    return capability_tuple(*vulkan_capability) <
           capability_tuple(*other.vulkan_capability);
  }
  if (vulkan_resources != other.vulkan_resources) {
    if (!vulkan_resources || !other.vulkan_resources)
      return !vulkan_resources;
    return resources_tuple(*vulkan_resources) <
           resources_tuple(*other.vulkan_resources);
  }
  return std::tuple(n_split_alignment, target_n_job_width, max_n_jobs,
                    prepared_semantic_identity) <
         std::tuple(other.n_split_alignment, other.target_n_job_width,
                    other.max_n_jobs, other.prepared_semantic_identity);
}

void PhysicalGemmOperation::validate() const {
  request.validate();
  job.validate();
  operation.validate();
  if (!unit.is_valid() || request_epoch == 0 || rows == 0 || !backend_binding ||
      !completion_route)
    throw std::invalid_argument("invalid physical GEMM operation identity");
  compatibility.validate();
  if (unit.request_id.raw_id() != request.value ||
      unit.unit_index != compatibility.execution_unit)
    throw std::invalid_argument("physical GEMM operation identity mismatch");
  if (backend_binding->domain() != compatibility.domain ||
      backend_binding->place() != compatibility.place ||
      backend_binding->backend() != compatibility.backend ||
      backend_binding->semantic_identity() !=
          compatibility.prepared_semantic_identity)
    throw std::invalid_argument("backend binding does not match compatibility");
  if (compatibility.domain == ServingExecutionDomain::Cpu) {
    const auto cpu = std::dynamic_pointer_cast<const CpuPhysicalGemmBinding>(
        backend_binding);
    if (!cpu || cpu->prepared_gemm().uses_cpu_block32_int16_input() !=
                    compatibility.cpu_block32_int16_input)
      throw std::invalid_argument("CPU converted-input identity mismatch");
  }
  if (compatibility.domain == ServingExecutionDomain::Cpu &&
      compatibility.weight_format == PhysicalGemmWeightFormat::Mxfp4E2m1E8m0) {
    const auto cpu = std::dynamic_pointer_cast<const CpuPhysicalGemmBinding>(
        backend_binding);
    if (!cpu)
      throw std::invalid_argument("CPU physical GEMM binding is invalid");
    const auto &prepared = cpu->prepared_gemm();
    auto weight_bytes = prepared.borrowed_weight_size_bytes();
    if (prepared.borrowed_weight_data() && weight_bytes == 0)
      weight_bytes = checked_mul(checked_mul(compatibility.k, compatibility.n),
                                 sizeof(float));
    const auto *auxiliary = prepared.borrowed_auxiliary_weight_data();
    const auto auxiliary_bytes =
        prepared.borrowed_auxiliary_weight_size_bytes();
    if (prepared.input_dim() <= 0 || prepared.output_dim() <= 0 ||
        static_cast<std::size_t>(prepared.input_dim()) != compatibility.k ||
        static_cast<std::size_t>(prepared.output_dim()) != compatibility.n ||
        prepared.borrowed_weight_data() !=
            reinterpret_cast<const float *>(compatibility.weight.host_data) ||
        weight_bytes != compatibility.weight.size_bytes ||
        prepared.borrowed_bias_data() !=
            (compatibility.bias ? reinterpret_cast<const float *>(
                                      compatibility.bias->host_data)
                                : nullptr) ||
        auxiliary != (compatibility.auxiliary_weight
                          ? compatibility.auxiliary_weight->host_data
                          : nullptr) ||
        auxiliary_bytes != (compatibility.auxiliary_weight
                                ? compatibility.auxiliary_weight->size_bytes
                                : 0))
      throw std::invalid_argument(
          "prepared backend does not match physical weight authority");
  }
  input.validate(checked_mul(checked_mul(rows, compatibility.k),
                             physical_gemm_dtype_size(
                                 compatibility.input_dtype)));
  output.validate(checked_mul(checked_mul(rows, compatibility.n),
                              physical_gemm_dtype_size(
                                  compatibility.output_dtype)));
  if (input.place != compatibility.place || output.place != compatibility.place)
    throw std::invalid_argument("physical GEMM operand place mismatch");
  const auto input_bytes = checked_mul(
      checked_mul(rows, compatibility.k),
      physical_gemm_dtype_size(compatibility.input_dtype));
  const auto output_bytes = checked_mul(
      checked_mul(rows, compatibility.n),
      physical_gemm_dtype_size(compatibility.output_dtype));
  if (compatibility.domain == ServingExecutionDomain::Device) {
    if (!compatibility.vulkan_resources)
      ::vulformer::process_fatal_invariant("physical gemm operation invariant");
    auto required_allocation =
        checked_add(compatibility.weight.size_bytes, input_bytes);
    required_allocation = checked_add(required_allocation, output_bytes);
    if (compatibility.auxiliary_weight)
      required_allocation = checked_add(
          required_allocation, compatibility.auxiliary_weight->size_bytes);
    if (compatibility.bias)
      required_allocation =
          checked_add(required_allocation, compatibility.bias->size_bytes);
    const auto largest_range = std::max(
        {compatibility.weight.size_bytes, input_bytes, output_bytes,
         compatibility.auxiliary_weight
             ? compatibility.auxiliary_weight->size_bytes
             : std::size_t{0},
         compatibility.bias ? compatibility.bias->size_bytes : std::size_t{0}});
    if (compatibility.vulkan_resources->largest_storage_range_bytes <
            largest_range ||
        compatibility.vulkan_resources->requested_device_local_bytes <
            required_allocation)
      throw std::invalid_argument(
          "Vulkan operation resource declaration is incomplete");
  }
  if (compatibility.input_bridge.kind == PhysicalBridgeKind::Resident) {
    if (input_transfer ||
        input.place != compatibility.input_bridge.source_place ||
        input.memory_kind != compatibility.input_bridge.source_memory ||
        input.place != compatibility.input_bridge.destination_place ||
        input.memory_kind != compatibility.input_bridge.destination_memory)
      throw std::invalid_argument(
          "resident input does not match bridge storage");
  } else {
    if (!input_transfer ||
        input_transfer->contract != compatibility.input_bridge ||
        input_transfer->destination != input)
      throw std::invalid_argument("input bridge authority mismatch");
    input_transfer->validate(input_bytes, compatibility.domain,
                             compatibility.place, true);
  }
  if (compatibility.output_bridge.kind == PhysicalBridgeKind::Resident) {
    if (output_transfer ||
        output.place != compatibility.output_bridge.source_place ||
        output.memory_kind != compatibility.output_bridge.source_memory ||
        output.place != compatibility.output_bridge.destination_place ||
        output.memory_kind != compatibility.output_bridge.destination_memory)
      throw std::invalid_argument(
          "resident output does not match bridge storage");
  } else {
    if (!output_transfer ||
        output_transfer->contract != compatibility.output_bridge ||
        output_transfer->source != output)
      throw std::invalid_argument("output bridge authority mismatch");
    output_transfer->validate(output_bytes, compatibility.domain,
                              compatibility.place, false);
  }
}

PhysicalGemmBackendBinding::PhysicalGemmBackendBinding(
    std::uint64_t semantic_identity)
    : semantic_identity_(semantic_identity) {
  if (semantic_identity_ == 0)
    throw std::invalid_argument("invalid physical backend semantic identity");
}
std::uint64_t PhysicalGemmBackendBinding::semantic_identity() const noexcept {
  return semantic_identity_;
}

CpuPhysicalGemmBinding::CpuPhysicalGemmBinding(PreparedGemm prepared_gemm,
                                               std::uint64_t semantic_identity)
    : PhysicalGemmBackendBinding(semantic_identity),
      prepared_gemm_(std::move(prepared_gemm)) {
  if (!prepared_gemm_ ||
      prepared_gemm_.backend_kind() != GemmBackendKind::Cpu ||
      !prepared_gemm_.place().is_cpu() ||
      !prepared_gemm_.place().is_local_only())
    throw std::invalid_argument("invalid CPU physical GEMM binding");
}
ServingExecutionDomain CpuPhysicalGemmBinding::domain() const noexcept {
  return ServingExecutionDomain::Cpu;
}
const Place &CpuPhysicalGemmBinding::place() const noexcept {
  return prepared_gemm_.place();
}
GemmBackendKind CpuPhysicalGemmBinding::backend() const noexcept {
  return GemmBackendKind::Cpu;
}
const PreparedGemm &CpuPhysicalGemmBinding::prepared_gemm() const noexcept {
  return prepared_gemm_;
}

VulkanPhysicalGemmBinding::VulkanPhysicalGemmBinding(
    Place place, std::uint64_t semantic_identity)
    : PhysicalGemmBackendBinding(semantic_identity), place_(std::move(place)) {
  place_.validate();
  if (!place_.is_gpu() || !place_.is_local_only())
    throw std::invalid_argument("Vulkan physical GEMM requires a local GPU");
}

ServingExecutionDomain VulkanPhysicalGemmBinding::domain() const noexcept {
  return ServingExecutionDomain::Device;
}
const Place &VulkanPhysicalGemmBinding::place() const noexcept {
  return place_;
}
GemmBackendKind VulkanPhysicalGemmBinding::backend() const noexcept {
  return GemmBackendKind::Vulkan;
}

const PhysicalGemmCompatibilityKey &
PhysicalGemmReadyCandidate::compatibility() const noexcept {
  return compatibility_;
}
std::uint64_t
PhysicalGemmReadyCandidate::oldest_ready_sequence() const noexcept {
  return oldest_ready_sequence_;
}
std::uint64_t PhysicalGemmReadyCandidate::revision() const noexcept {
  return revision_;
}
std::size_t PhysicalGemmReadyCandidate::eligible_members() const noexcept {
  return eligible_members_;
}
std::size_t PhysicalGemmReadyCandidate::useful_members() const noexcept {
  return useful_members_;
}
std::size_t PhysicalGemmReadyCandidate::useful_packed_rows() const noexcept {
  return useful_packed_rows_;
}

PhysicalGemmClaim::PhysicalGemmClaim(
    PhysicalGemmCompatibilityKey &&compatibility,
    std::vector<PhysicalGemmClaimMember> &&members,
    std::size_t total_packed_rows,
    std::shared_ptr<std::atomic_size_t> outstanding) noexcept
    : compatibility_(std::move(compatibility)), members_(std::move(members)),
      total_packed_rows_(total_packed_rows),
      outstanding_(std::move(outstanding)) {}

PhysicalGemmClaim::PhysicalGemmClaim(PhysicalGemmClaim &&other) noexcept
    : compatibility_(std::move(other.compatibility_)),
      members_(std::move(other.members_)),
      total_packed_rows_(other.total_packed_rows_),
      delivered_(other.delivered_),
      outstanding_(std::move(other.outstanding_)) {
  other.delivered_ = true;
}
PhysicalGemmClaim &
PhysicalGemmClaim::operator=(PhysicalGemmClaim &&other) noexcept {
  if (this == &other)
    return *this;
  if (!members_.empty() && !delivered_)
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  if (outstanding_)
    outstanding_->fetch_sub(1);
  compatibility_ = std::move(other.compatibility_);
  members_ = std::move(other.members_);
  total_packed_rows_ = other.total_packed_rows_;
  delivered_ = other.delivered_;
  outstanding_ = std::move(other.outstanding_);
  other.delivered_ = true;
  return *this;
}
PhysicalGemmClaim::~PhysicalGemmClaim() {
  if (!members_.empty() && !delivered_)
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  if (outstanding_)
    outstanding_->fetch_sub(1);
}
PhysicalGemmClaim::operator bool() const noexcept {
  return !members_.empty() && !delivered_;
}
PhysicalGemmDirectClaimPreparation::operator bool() const noexcept {
  return !consumed_ && bucket_set_identity_ != nullptr &&
         limits_.max_members != 0 && limits_.max_packed_rows != 0 &&
         members_.capacity() >= limits_.max_members;
}
const PhysicalGemmCompatibilityKey &PhysicalGemmClaim::compatibility() const {
  if (!*this)
    throw std::logic_error("physical GEMM claim is empty");
  return compatibility_;
}
std::span<const PhysicalGemmClaimMember>
PhysicalGemmClaim::members() const noexcept {
  return members_;
}
std::size_t PhysicalGemmClaim::total_packed_rows() const noexcept {
  return total_packed_rows_;
}
void PhysicalGemmClaim::complete() noexcept {
  if (delivered_ || members_.empty())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  for (const auto &member : members_) {
    const auto &operation = member.operation;
    operation.completion_route->deliver({operation.request, operation.job,
                                         operation.unit, operation.operation,
                                         operation.request_epoch});
  }
  delivered_ = true;
  members_.clear();
}
void PhysicalGemmClaim::discard_for_shutdown() noexcept {
  if (delivered_ || members_.empty())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  delivered_ = true;
  members_.clear();
}

void PhysicalGemmClaim::relinquish_to_single_gpu_execution() noexcept {
  if (delivered_ || members_.empty())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  delivered_ = true;
  members_.clear();
}

void PhysicalGemmReadyBuckets::publish(PhysicalGemmOperation operation) {
  std::vector<PhysicalGemmOperation> operations;
  operations.push_back(std::move(operation));
  publish_batch(std::move(operations));
}

void PhysicalGemmReadyBuckets::publish_batch(
    std::vector<PhysicalGemmOperation> operations) {
  static_assert(std::is_nothrow_move_constructible_v<ReadyMember>);
  if (operations.empty())
    throw std::invalid_argument("physical GEMM publication batch is empty");
  for (const auto &operation : operations)
    operation.validate();
  for (std::size_t i = 0; i < operations.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (operations[i].operation == operations[j].operation)
        throw std::invalid_argument("duplicate physical GEMM publication");

  std::map<PhysicalGemmCompatibilityKey, std::size_t> incoming_counts;
  for (const auto &operation : operations)
    ++incoming_counts[operation.compatibility];
  std::map<PhysicalGemmCompatibilityKey, Bucket> prepared_buckets;
  for (const auto &[compatibility, count] : incoming_counts) {
    Bucket bucket;
    bucket.members.reserve(count);
    prepared_buckets.emplace(compatibility, std::move(bucket));
  }

  std::lock_guard lock(mutex_);
  for (const auto &operation : operations)
    for (const auto &[_, bucket] : buckets_)
      for (const auto &member : bucket.members)
        if (member.operation.operation == operation.operation)
          throw std::invalid_argument("duplicate physical GEMM publication");

  if (operations.size() >
      std::numeric_limits<std::uint64_t>::max() - next_ready_sequence_)
    throw std::overflow_error("physical GEMM ready sequence overflows");
  if (operations.size() > std::numeric_limits<std::size_t>::max() -
                              ready_members_.load(std::memory_order_relaxed))
    throw std::overflow_error("physical GEMM ready member count overflows");
  for (const auto &[compatibility, count] : incoming_counts) {
    auto found = buckets_.find(compatibility);
    const auto revision =
        found == buckets_.end() ? std::uint64_t{1} : found->second.revision;
    if (count > std::numeric_limits<std::uint64_t>::max() - revision)
      throw std::overflow_error("physical GEMM bucket revision overflows");
    if (found != buckets_.end()) {
      if (count >
          found->second.members.max_size() - found->second.members.size())
        throw std::length_error("physical GEMM ready bucket is too large");
      found->second.members.reserve(found->second.members.size() + count);
    }
  }

  const auto first_sequence = next_ready_sequence_;
  [&]() noexcept {
    for (const auto &[compatibility, _] : incoming_counts) {
      if (buckets_.find(compatibility) != buckets_.end())
        continue;
      auto node = prepared_buckets.extract(compatibility);
      if (node.empty() || !buckets_.insert(std::move(node)).inserted)
        ::vulformer::process_fatal_invariant("physical gemm operation invariant");
    }
    for (std::size_t index = 0; index < operations.size(); ++index) {
      auto found = buckets_.find(operations[index].compatibility);
      if (found == buckets_.end())
        ::vulformer::process_fatal_invariant("physical gemm operation invariant");
      found->second.members.push_back(
          {std::move(operations[index]), first_sequence + index});
      ++found->second.revision;
    }
    next_ready_sequence_ = first_sequence + operations.size();
    ready_members_.fetch_add(operations.size(), std::memory_order_release);
  }();
}

PhysicalGemmDirectClaimPreparation
PhysicalGemmReadyBuckets::prepare_direct_claim(
    PhysicalGemmCompatibilityKey compatibility,
    PhysicalGemmCandidateLimits limits) {
  compatibility.validate();
  if (limits.max_members == 0 || limits.max_packed_rows == 0)
    throw std::invalid_argument(
        "physical GEMM direct preparation requires bounded members");
  PhysicalGemmDirectClaimPreparation preparation;
  preparation.compatibility_ = std::move(compatibility);
  preparation.reserved_limits_ = limits;
  preparation.limits_ = limits;
  preparation.members_.reserve(limits.max_members);
  preparation.bucket_set_identity_ = bucket_set_identity_;

  std::map<PhysicalGemmCompatibilityKey, Bucket> prepared_bucket;
  prepared_bucket.try_emplace(preparation.compatibility_);
  std::lock_guard lock(mutex_);
  auto found = buckets_.find(preparation.compatibility_);
  if (found == buckets_.end()) {
    auto node = prepared_bucket.extract(preparation.compatibility_);
    auto inserted = buckets_.insert(std::move(node));
    if (!inserted.inserted)
      ::vulformer::process_fatal_invariant("physical gemm operation invariant");
    found = inserted.position;
  }
  if (!found->second.members.empty())
    throw std::invalid_argument(
        "physical GEMM direct preparation requires an empty bucket");
  return preparation;
}

void PhysicalGemmReadyBuckets::bind_direct_claim_limits(
    PhysicalGemmDirectClaimPreparation &preparation,
    PhysicalGemmCandidateLimits limits) const {
  if (!preparation ||
      preparation.bucket_set_identity_ != bucket_set_identity_ ||
      !limits.max_members || !limits.max_packed_rows ||
      limits.max_members > preparation.reserved_limits_.max_members ||
      limits.max_packed_rows > preparation.reserved_limits_.max_packed_rows)
    throw std::invalid_argument("invalid physical GEMM cohort limits");
  preparation.limits_ = limits;
}

PhysicalGemmClaim PhysicalGemmReadyBuckets::publish_prepared_and_claim(
    PhysicalGemmDirectClaimPreparation preparation,
    PhysicalGemmOperation operation) {
  if (!preparation || preparation.bucket_set_identity_ != bucket_set_identity_)
    throw std::invalid_argument("invalid physical GEMM direct preparation");
  operation.validate();
  if (operation.compatibility != preparation.compatibility_ ||
      operation.rows > preparation.limits_.max_packed_rows)
    throw std::invalid_argument(
        "physical GEMM operation does not match direct preparation");
  const auto rows = operation.rows;
  preparation.members_.push_back({std::move(operation), 0, rows});
  preparation.consumed_ = true;

  auto claim_compatibility = std::move(preparation.compatibility_);
  std::lock_guard lock(mutex_);
  for (const auto &[_, bucket] : buckets_)
    for (const auto &existing : bucket.members)
      if (existing.operation.operation ==
          preparation.members_.front().operation.operation)
        throw std::invalid_argument("duplicate physical GEMM publication");
  auto found = buckets_.find(claim_compatibility);
  if (found == buckets_.end() || !found->second.members.empty())
    throw std::invalid_argument(
        "physical GEMM prepared direct claim lost its empty bucket");
  if (found->second.revision > std::numeric_limits<std::uint64_t>::max() - 2 ||
      preparation.members_.size() >
          std::numeric_limits<std::uint64_t>::max() - next_ready_sequence_)
    throw std::overflow_error("physical GEMM direct claim counter overflows");
  if (outstanding_claims_->load() == std::numeric_limits<std::size_t>::max())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  [&]() noexcept {
    found->second.revision += 2;
    ++next_ready_sequence_;
    outstanding_claims_->fetch_add(1);
  }();
  return PhysicalGemmClaim(std::move(claim_compatibility),
                           std::move(preparation.members_), rows,
                           outstanding_claims_);
}

PhysicalGemmClaim PhysicalGemmReadyBuckets::publish_prepared_and_claim(
    PhysicalGemmDirectClaimPreparation preparation,
    std::vector<PhysicalGemmOperation> operations) {
  return publish_prepared_and_claim(std::move(preparation),
                                    std::span(operations));
}

PhysicalGemmClaim PhysicalGemmReadyBuckets::publish_prepared_and_claim(
    PhysicalGemmDirectClaimPreparation preparation,
    std::span<PhysicalGemmOperation> operations) {
  if (!preparation ||
      preparation.bucket_set_identity_ != bucket_set_identity_ ||
      operations.empty() || operations.size() > preparation.limits_.max_members)
    throw std::invalid_argument("invalid physical GEMM prepared batch");
  std::size_t packed = 0;
  for (auto &operation : operations) {
    operation.validate();
    if (operation.compatibility != preparation.compatibility_)
      throw std::invalid_argument(
          "physical GEMM operation does not match prepared batch");
    const auto begin = packed;
    packed = checked_add(packed, operation.rows);
    if (packed > preparation.limits_.max_packed_rows)
      throw std::invalid_argument(
          "physical GEMM prepared batch exceeds row limit");
    preparation.members_.push_back({std::move(operation), begin, packed});
  }
  for (std::size_t i = 0; i < preparation.members_.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (preparation.members_[i].operation.operation ==
          preparation.members_[j].operation.operation)
        throw std::invalid_argument("duplicate physical GEMM publication");
  preparation.consumed_ = true;

  auto claim_compatibility = std::move(preparation.compatibility_);
  std::lock_guard lock(mutex_);
  for (const auto &candidate : preparation.members_)
    for (const auto &[_, bucket] : buckets_)
      for (const auto &existing : bucket.members)
        if (existing.operation.operation == candidate.operation.operation)
          throw std::invalid_argument("duplicate physical GEMM publication");
  auto found = buckets_.find(claim_compatibility);
  if (found == buckets_.end() || !found->second.members.empty())
    throw std::invalid_argument(
        "physical GEMM prepared batch lost its empty bucket");
  if (found->second.revision > std::numeric_limits<std::uint64_t>::max() - 2 ||
      preparation.members_.size() >
          std::numeric_limits<std::uint64_t>::max() - next_ready_sequence_)
    throw std::overflow_error("physical GEMM prepared claim counter overflows");
  if (outstanding_claims_->load() == std::numeric_limits<std::size_t>::max())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  [&]() noexcept {
    found->second.revision += 2;
    next_ready_sequence_ += preparation.members_.size();
    outstanding_claims_->fetch_add(1);
  }();
  return PhysicalGemmClaim(std::move(claim_compatibility),
                           std::move(preparation.members_), packed,
                           outstanding_claims_);
}

PhysicalGemmClaim PhysicalGemmReadyBuckets::publish_batch_and_claim(
    std::vector<PhysicalGemmOperation> operations,
    PhysicalGemmCandidateLimits limits) {
  static_assert(std::is_nothrow_move_constructible_v<ReadyMember>);
  if (operations.empty())
    throw std::invalid_argument("physical GEMM publication batch is empty");
  if (limits.max_members == 0 || limits.max_packed_rows == 0)
    throw std::invalid_argument("physical GEMM candidate limits are zero");
  if (operations.size() > limits.max_members)
    throw std::invalid_argument(
        "physical GEMM publication exceeds member limit");
  std::size_t total_rows = 0;
  auto claim_compatibility = operations.front().compatibility;
  for (const auto &operation : operations) {
    operation.validate();
    if (operation.compatibility != claim_compatibility)
      throw std::invalid_argument(
          "physical GEMM publication batch is not compatible");
    total_rows = checked_add(total_rows, operation.rows);
    if (total_rows > limits.max_packed_rows)
      throw std::invalid_argument(
          "physical GEMM publication exceeds row limit");
  }
  for (std::size_t i = 0; i < operations.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (operations[i].operation == operations[j].operation)
        throw std::invalid_argument("duplicate physical GEMM publication");

  std::vector<PhysicalGemmClaimMember> members;
  members.reserve(operations.size());
  std::size_t packed = 0;
  for (auto &operation : operations) {
    const auto begin = packed;
    packed = checked_add(packed, operation.rows);
    members.push_back({std::move(operation), begin, packed});
  }
  if (packed != total_rows)
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  std::map<PhysicalGemmCompatibilityKey, Bucket> prepared_bucket;
  prepared_bucket.try_emplace(claim_compatibility);

  std::lock_guard lock(mutex_);
  for (const auto &member_to_claim : members)
    for (const auto &[_, bucket] : buckets_)
      for (const auto &member : bucket.members)
        if (member.operation.operation == member_to_claim.operation.operation)
          throw std::invalid_argument("duplicate physical GEMM publication");
  auto found = buckets_.find(claim_compatibility);
  if (found != buckets_.end() && !found->second.members.empty())
    throw std::invalid_argument(
        "physical GEMM direct claim requires an empty compatibility bucket");
  if (members.size() >
      std::numeric_limits<std::uint64_t>::max() - next_ready_sequence_)
    throw std::overflow_error("physical GEMM ready sequence overflows");
  const auto revision =
      found == buckets_.end() ? std::uint64_t{1} : found->second.revision;
  const auto remaining_revision =
      std::numeric_limits<std::uint64_t>::max() - revision;
  if (members.size() >= remaining_revision)
    throw std::overflow_error("physical GEMM bucket revision overflows");
  if (outstanding_claims_->load() == std::numeric_limits<std::size_t>::max())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");

  const auto next_sequence = next_ready_sequence_ + members.size();
  [&]() noexcept {
    if (found == buckets_.end()) {
      auto node = prepared_bucket.extract(claim_compatibility);
      auto inserted = buckets_.insert(std::move(node));
      if (!inserted.inserted)
        ::vulformer::process_fatal_invariant("physical gemm operation invariant");
      found = inserted.position;
    }
    found->second.revision += members.size() + 1;
    next_ready_sequence_ = next_sequence;
    outstanding_claims_->fetch_add(1);
  }();
  return PhysicalGemmClaim(std::move(claim_compatibility), std::move(members),
                           packed, outstanding_claims_);
}

std::vector<PhysicalGemmReadyCandidate>
PhysicalGemmReadyBuckets::candidates(PhysicalGemmCandidateLimits limits) const {
  if (limits.max_members == 0 || limits.max_packed_rows == 0)
    throw std::invalid_argument("physical GEMM candidate limits are zero");
  std::lock_guard lock(mutex_);
  std::vector<PhysicalGemmReadyCandidate> result;
  result.reserve(buckets_.size());
  for (const auto &[key, bucket] : buckets_) {
    if (bucket.members.empty())
      continue;
    PhysicalGemmReadyCandidate candidate;
    candidate.compatibility_ = key;
    candidate.limits_ = limits;
    candidate.oldest_ready_sequence_ = bucket.members.front().ready_sequence;
    candidate.eligible_members_ = bucket.members.size();
    candidate.revision_ = bucket.revision;
    candidate.bucket_set_identity_ = bucket_set_identity_;
    for (const auto &member : bucket.members) {
      if (candidate.useful_members_ == limits.max_members ||
          member.operation.rows >
              limits.max_packed_rows - candidate.useful_packed_rows_)
        break;
      candidate.useful_packed_rows_ =
          checked_add(candidate.useful_packed_rows_, member.operation.rows);
      ++candidate.useful_members_;
      candidate.snapshot_members_.push_back(member.operation.operation);
    }
    result.push_back(std::move(candidate));
  }
  return result;
}

std::vector<PhysicalGemmReadyCandidate>
PhysicalGemmReadyBuckets::device_candidates(
    const Place &exact_device, PhysicalGemmCandidateLimits limits) const {
  exact_device.validate();
  if (!exact_device.is_gpu() || !exact_device.is_local_only())
    throw std::invalid_argument(
        "physical GEMM device snapshot requires an exact local GPU");
  auto snapshot = candidates(limits);
  snapshot.erase(
      std::remove_if(snapshot.begin(), snapshot.end(),
                     [&](const PhysicalGemmReadyCandidate &candidate) {
                       return candidate.compatibility().domain !=
                                  ServingExecutionDomain::Device ||
                              candidate.compatibility().place != exact_device;
                     }),
      snapshot.end());
  return snapshot;
}

std::optional<PhysicalGemmClaim> PhysicalGemmReadyBuckets::claim_exact(
    const PhysicalGemmReadyCandidate &candidate) {
  static_assert(std::is_nothrow_move_constructible_v<ReadyMember>);
  static_assert(std::is_nothrow_move_assignable_v<ReadyMember>);
  if (candidate.snapshot_members_.empty() || candidate.useful_members_ == 0 ||
      candidate.limits_.max_members == 0 ||
      candidate.limits_.max_packed_rows == 0 ||
      candidate.bucket_set_identity_ != bucket_set_identity_)
    return std::nullopt;
  std::lock_guard lock(mutex_);
  auto found = buckets_.find(candidate.compatibility_);
  if (found == buckets_.end() ||
      found->second.revision != candidate.revision_ ||
      found->second.members.size() != candidate.eligible_members_ ||
      found->second.members.size() < candidate.snapshot_members_.size() ||
      found->second.members.front().ready_sequence !=
          candidate.oldest_ready_sequence_ ||
      candidate.snapshot_members_.size() != candidate.useful_members_ ||
      candidate.snapshot_members_.size() > candidate.limits_.max_members)
    return std::nullopt;
  auto &bucket = found->second;
  std::size_t verified_rows = 0;
  std::vector<std::size_t> packed_ends;
  packed_ends.reserve(candidate.snapshot_members_.size());
  for (std::size_t i = 0; i < candidate.snapshot_members_.size(); ++i) {
    if (bucket.members[i].operation.operation !=
            candidate.snapshot_members_[i] ||
        bucket.members[i].operation.rows >
            candidate.limits_.max_packed_rows - verified_rows)
      return std::nullopt;
    verified_rows += bucket.members[i].operation.rows;
    packed_ends.push_back(verified_rows);
  }
  if (verified_rows != candidate.useful_packed_rows_)
    return std::nullopt;
  auto claim_compatibility = candidate.compatibility_;
  std::vector<PhysicalGemmClaimMember> members;
  members.reserve(candidate.snapshot_members_.size());
  if (bucket.revision == std::numeric_limits<std::uint64_t>::max() ||
      outstanding_claims_->load() == std::numeric_limits<std::size_t>::max())
    ::vulformer::process_fatal_invariant("physical gemm operation invariant");
  [&]() noexcept {
    for (std::size_t i = 0; i < packed_ends.size(); ++i)
      members.push_back({std::move(bucket.members[i].operation),
                         i == 0 ? 0 : packed_ends[i - 1], packed_ends[i]});
    bucket.members.erase(bucket.members.begin(),
                         bucket.members.begin() + members.size());
    ++bucket.revision;
    const auto prior =
        ready_members_.fetch_sub(members.size(), std::memory_order_release);
    if (prior < members.size())
      ::vulformer::process_fatal_invariant("physical gemm operation invariant");
    outstanding_claims_->fetch_add(1);
  }();
  return PhysicalGemmClaim(std::move(claim_compatibility), std::move(members),
                           verified_rows, outstanding_claims_);
}

std::size_t PhysicalGemmReadyBuckets::ready_count() const noexcept {
  return ready_members_.load(std::memory_order_acquire);
}
std::size_t PhysicalGemmReadyBuckets::outstanding_claims() const noexcept {
  return outstanding_claims_->load();
}

} // namespace vulformer
