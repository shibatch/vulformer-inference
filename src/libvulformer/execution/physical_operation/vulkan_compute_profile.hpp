#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace vulformer {

// Immutable physical-device capability and resource contracts shared by host
// planning and selected Vulkan lowering. Device interrogation and execution
// remain with the runtime/provider; these queries perform neither.

enum class VulkanTimestampAvailability {
  Unsupported,
  Supported,
};

enum class VulkanFloatControlsSource : std::uint8_t {
  Unavailable,
  KhrExtension,
  Vulkan12Core,
};

enum class VulkanFloatControlsIndependence : std::uint8_t {
  ThirtyTwoBitOnly,
  All,
  None,
  Unavailable,
};

enum class VulkanFloatingPointWidth : std::uint8_t {
  Float16 = 1u << 0,
  Float32 = 1u << 1,
  Float64 = 1u << 2,
};

constexpr std::uint8_t
vulkan_floating_point_width_bit(VulkanFloatingPointWidth width) noexcept {
  return static_cast<std::uint8_t>(width);
}

// Describes every floating-point width used by one compiled module and the
// exact execution modes that module requests for each width.
struct VulkanFloatControlModuleRequirements {
  std::uint8_t used_width_bits = 0;
  std::uint8_t signed_zero_inf_nan_preserve_width_bits = 0;
  std::uint8_t denorm_preserve_width_bits = 0;
  std::uint8_t rounding_mode_rte_width_bits = 0;

  bool operator==(const VulkanFloatControlModuleRequirements &) const = default;
};

// Retains the queried float controls for the exact selected physical device.
// These properties authorize execution modes; they do not by themselves prove
// that a compiled kernel requests those modes.
struct VulkanFloatControlSnapshot {
  VulkanFloatControlsSource source = VulkanFloatControlsSource::Unavailable;
  VulkanFloatControlsIndependence denorm_independence =
      VulkanFloatControlsIndependence::Unavailable;
  VulkanFloatControlsIndependence rounding_independence =
      VulkanFloatControlsIndependence::Unavailable;
  std::uint8_t signed_zero_inf_nan_preserve_width_bits = 0;
  std::uint8_t denorm_preserve_width_bits = 0;
  std::uint8_t rounding_mode_rte_width_bits = 0;

  bool operator==(const VulkanFloatControlSnapshot &) const = default;
};

struct VulkanComputeCapabilitySnapshot {
  std::uint32_t api_version = 0;
  bool compute_queue = false;
  bool storage_buffers = false;
  std::uint64_t max_storage_buffer_range = 0;
  // maintenance4 reports the physical VkBuffer size limit separately from
  // the byte range exposed by one storage-buffer descriptor. Zero means the
  // device did not expose that property through this runtime's query path.
  std::uint64_t max_buffer_size = 0;
  // Enabled device feature; runtime-created compute modules request matching
  // addressing. It removes the descriptor range cap, not physical budgets.
  bool shader_64bit_indexing = false;
  std::uint32_t max_per_stage_storage_buffers = 0;
  std::uint32_t max_descriptor_set_storage_buffers = 0;
  std::uint32_t max_workgroup_invocations = 0;
  std::uint32_t max_workgroup_size_x = 0;
  std::uint32_t max_workgroup_size_y = 0;
  std::uint32_t max_workgroup_size_z = 0;
  std::uint32_t max_workgroup_count_x = 0;
  std::uint32_t max_workgroup_count_y = 0;
  std::uint32_t max_workgroup_count_z = 0;
  std::uint32_t max_compute_shared_memory_size = 0;
  std::uint64_t min_storage_buffer_offset_alignment = 0;
  std::uint64_t non_coherent_atom_size = 0;
  std::uint32_t max_push_constants_size = 0;
  std::uint32_t max_memory_allocation_count = 0;
  bool shader_int32 = false;
  // Required GSP integer mass/CDF arithmetic; queried before device creation.
  bool shader_int64 = false;
  bool shader_int16 = false;
  bool shader_float32 = false;
  // Optional fast-decode capability. It permits one cohort dispatch to select
  // the request-local K/V storage-buffer descriptors by workgroup index.
  bool storage_buffer_array_dynamic_indexing = false;
  bool storage_buffer_16bit = false;
  bool device_local_memory_type = false;
  bool host_visible_coherent_memory_type = false;
  // Capacity of the heap selected for storage/transfer device-local buffers,
  // not the maximum across unrelated device-local heaps.
  std::uint64_t device_local_capacity_bytes = 0;

  // Optional observability. These fields never narrow the minimum profile or
  // participate in physical compatibility/co-bucketing.
  std::uint32_t timestamp_valid_bits = 0;
  float timestamp_period = 0.0f;
  bool timestamp_compute_and_graphics = false;
  VulkanTimestampAvailability timestamp_availability =
      VulkanTimestampAvailability::Unsupported;

  // Observed capabilities. They are deliberately not baseline requirements.
  bool float16 = false;
  bool bfloat16 = false;
  bool integer_dot = false;
  bool subgroup = false;
  // Fused resident attention requires arithmetic collectives in the compute
  // stage; subgroup presence alone does not authorize those instructions.
  bool subgroup_arithmetic = false;
  // The llama-tile integer-dot attention candidate also uses clustered max
  // and XOR shuffles; arithmetic alone does not authorize either operation.
  bool subgroup_clustered = false;
  bool subgroup_shuffle = false;
  // An exact shuffle tree is a separate optional operation class; arithmetic
  // collectives do not authorize relative lane exchange.
  bool subgroup_shuffle_relative = false;
  std::uint32_t subgroup_size = 0;
  bool cooperative_matrix = false;
  // NV tensor-addressed workgroup matrices are a separate optional attention
  // candidate. The KHR matrix bit alone does not authorize that shader.
  bool cooperative_matrix_nv2 = false;
  bool cooperative_matrix_prefill_64x32 = false;
  bool cooperative_matrix_projection_128x128x32 = false;
  bool cooperative_matrix_projection_128x64x64 = false;
  bool cooperative_matrix_projection_256x128x32 = false;
  // Signed eight-bit inputs, INT32 dot and FP32 accumulation on a
  // 16-by-64 output tile with K depth 32, per advertised workgroup size.
  bool cooperative_matrix_int8_16x64x32 = false;
  bool cooperative_matrix_int8_16x64x32_local64 = false;
  bool vendor_extension = false;
  std::uint32_t driver_version = 0;
  VulkanFloatControlSnapshot float_controls;
  // Explicit process diagnostic for Mesa llvmpipe only. The queried bits
  // above remain the driver's actual report; this permits a forced attempt
  // when its sole missing Correctness property is Float32 denorm preserve.
  bool forced_correctness_lavapipe_float32_denorm = false;

  // One storage view uses the device's physical-buffer limit when its compute
  // modules request enabled64-bit indexing. Without a known physical bound,
  // allocation remains constrained by the runtime budget and driver. Other
  // devices retain their descriptor range and any smaller physical limit.
  std::uint64_t single_storage_buffer_limit() const noexcept {
    if (shader_64bit_indexing)
      return max_buffer_size ? max_buffer_size
                             : std::numeric_limits<std::uint64_t>::max();
    return max_buffer_size && max_buffer_size < max_storage_buffer_range
               ? max_buffer_size
               : max_storage_buffer_range;
  }
  // Descriptor windows keep shader offsets bounded independently of the
  // physical resident buffer. Preserve the existing arena layout up to the
  // actual physical-buffer limit.
  std::uint64_t model_resident_buffer_limit() const noexcept {
    return max_buffer_size;
  }
  // The same physical count bounds both a compute-stage view and its set.
  bool storage_buffer_descriptor_count_fits(
      std::uint64_t count) const noexcept {
    return count <= max_per_stage_storage_buffers &&
           count <= max_descriptor_set_storage_buffers;
  }

  bool operator==(const VulkanComputeCapabilitySnapshot &) const = default;
};

// Evaluates the selected device's properties and independence rules against
// the exact floating-point widths and modes declared by one compiled module.
bool supports_vulkan_float_controls(
    const VulkanComputeCapabilitySnapshot &capability,
    const VulkanFloatControlModuleRequirements &requirements) noexcept;

struct VulkanMinimumComputeProfile {
  std::uint32_t api_version = 0;
  std::uint64_t max_storage_buffer_range = 0;
  std::uint32_t per_stage_storage_buffers = 0;
  std::uint32_t descriptor_set_storage_buffers = 0;
  std::uint32_t workgroup_invocations = 0;
  std::uint32_t workgroup_size_x = 0;
  std::uint32_t workgroup_size_y = 0;
  std::uint32_t workgroup_size_z = 0;
  std::uint32_t workgroup_count_x = 0;
  std::uint32_t workgroup_count_y = 0;
  std::uint32_t workgroup_count_z = 0;
  std::uint64_t storage_buffer_offset_alignment = 0;
  std::uint64_t device_local_capacity_bytes = 0;

  bool operator==(const VulkanMinimumComputeProfile &) const = default;
};

struct VulkanOperationResourceRequirements {
  std::uint32_t storage_buffer_descriptors = 0;
  std::uint64_t largest_storage_range_bytes = 0;
  std::uint64_t requested_device_local_bytes = 0;
  std::uint64_t storage_buffer_offset = 0;
  std::uint32_t workgroup_invocations = 0;
  std::uint32_t workgroup_size_x = 0;
  std::uint32_t workgroup_size_y = 0;
  std::uint32_t workgroup_size_z = 0;
  std::uint32_t workgroup_count_x = 0;
  std::uint32_t workgroup_count_y = 0;
  std::uint32_t workgroup_count_z = 0;

  bool operator==(const VulkanOperationResourceRequirements &) const = default;
};

const VulkanMinimumComputeProfile &minimum_vulkan_compute_profile() noexcept;
void validate_vulkan_compute_capability(
    const VulkanComputeCapabilitySnapshot &capability);
void validate_vulkan_operation_resources(
    const VulkanComputeCapabilitySnapshot &capability,
    const VulkanOperationResourceRequirements &requirements);

} // namespace vulformer
