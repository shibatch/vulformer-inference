#include "execution/physical_operation/vulkan_compute_profile.hpp"
#include "core/checked/checked.hpp"

#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

constexpr std::uint32_t make_api_version(std::uint32_t major,
                                         std::uint32_t minor) noexcept {
  return (major << 22) | (minor << 12);
}

constexpr VulkanMinimumComputeProfile kMinimumProfile{
    make_api_version(1, 0),
    128ULL * 1024ULL * 1024ULL,
    4,
    4,
    256,
    256,
    16,
    1,
    65535,
    65535,
    1,
    256,
    128ULL * 1024ULL * 1024ULL,
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}

bool exact_workgroup_invocation_count(
    const VulkanOperationResourceRequirements &requirements) noexcept {
  const auto xy =
      checked::try_multiply(std::uint64_t{requirements.workgroup_size_x},
                            std::uint64_t{requirements.workgroup_size_y});
  if (!xy)
    return false;
  const auto xyz = checked::try_multiply(
      xy.value(), std::uint64_t{requirements.workgroup_size_z});
  if (!xyz)
    return false;
  return xyz.value() == requirements.workgroup_invocations;
}

} // namespace

bool supports_vulkan_float_controls(
    const VulkanComputeCapabilitySnapshot &capability,
    const VulkanFloatControlModuleRequirements &requirements) noexcept {
  constexpr auto f16 =
      vulkan_floating_point_width_bit(VulkanFloatingPointWidth::Float16);
  constexpr auto f32 =
      vulkan_floating_point_width_bit(VulkanFloatingPointWidth::Float32);
  constexpr auto f64 =
      vulkan_floating_point_width_bit(VulkanFloatingPointWidth::Float64);
  constexpr auto known_widths = f16 | f32 | f64;
  const auto used = requirements.used_width_bits;
  const auto requested = static_cast<std::uint8_t>(
      requirements.signed_zero_inf_nan_preserve_width_bits |
      requirements.denorm_preserve_width_bits |
      requirements.rounding_mode_rte_width_bits);
  if (!used || (used & ~known_widths) ||
      (requirements.signed_zero_inf_nan_preserve_width_bits & ~used) ||
      (requirements.denorm_preserve_width_bits & ~used) ||
      (requirements.rounding_mode_rte_width_bits & ~used))
    return false;
  if (!requested)
    return true;

  const auto &controls = capability.float_controls;
  const auto denorm_bits = static_cast<std::uint8_t>(
      controls.denorm_preserve_width_bits |
      (capability.forced_correctness_lavapipe_float32_denorm ? f32 : 0));
  if (controls.source == VulkanFloatControlsSource::Unavailable ||
      (requirements.signed_zero_inf_nan_preserve_width_bits &
       ~controls.signed_zero_inf_nan_preserve_width_bits) ||
      (requirements.denorm_preserve_width_bits & ~denorm_bits) ||
      (requirements.rounding_mode_rte_width_bits &
       ~controls.rounding_mode_rte_width_bits))
    return false;

  const auto independence_allows =
      [used, f32](std::uint8_t mode_widths,
                  VulkanFloatControlsIndependence value) {
        if (mode_widths == 0)
          return true;
        switch (value) {
        case VulkanFloatControlsIndependence::All:
          return true;
        case VulkanFloatControlsIndependence::ThirtyTwoBitOnly: {
          const auto non32_used = static_cast<std::uint8_t>(used & ~f32);
          const auto non32_modes =
              static_cast<std::uint8_t>(mode_widths & non32_used);
          return non32_modes == 0 || non32_modes == non32_used;
        }
        case VulkanFloatControlsIndependence::None:
          return mode_widths == used;
        case VulkanFloatControlsIndependence::Unavailable:
          return false;
        }
        return false;
      };
  return independence_allows(requirements.denorm_preserve_width_bits,
                             controls.denorm_independence) &&
         independence_allows(requirements.rounding_mode_rte_width_bits,
                             controls.rounding_independence);
}

const VulkanMinimumComputeProfile &minimum_vulkan_compute_profile() noexcept {
  return kMinimumProfile;
}

void validate_vulkan_compute_capability(
    const VulkanComputeCapabilitySnapshot &c) {
  const auto &p = minimum_vulkan_compute_profile();
  require(c.api_version >= p.api_version, "Vulkan API version below baseline");
  require(c.compute_queue, "Vulkan compute queue is unavailable");
  require(c.shader_int64, "Vulkan device lacks required shaderInt64 feature");
  require(c.storage_buffers, "Vulkan storage buffers are unavailable");
  require(c.max_storage_buffer_range >= p.max_storage_buffer_range,
          "Vulkan storage-buffer range below baseline");
  require(c.max_per_stage_storage_buffers >= p.per_stage_storage_buffers,
          "Vulkan per-stage storage-buffer limit below baseline");
  require(c.max_descriptor_set_storage_buffers >=
              p.descriptor_set_storage_buffers,
          "Vulkan descriptor-set storage-buffer limit below baseline");
  require(c.max_workgroup_invocations >= p.workgroup_invocations,
          "Vulkan workgroup invocation limit below baseline");
  require(c.max_workgroup_size_x >= p.workgroup_size_x &&
              c.max_workgroup_size_y >= p.workgroup_size_y &&
              c.max_workgroup_size_z >= p.workgroup_size_z,
          "Vulkan workgroup size below baseline");
  require(c.max_workgroup_count_x >= p.workgroup_count_x &&
              c.max_workgroup_count_y >= p.workgroup_count_y &&
              c.max_workgroup_count_z >= p.workgroup_count_z,
          "Vulkan workgroup count below baseline");
  require(c.min_storage_buffer_offset_alignment != 0 &&
              c.min_storage_buffer_offset_alignment <=
                  p.storage_buffer_offset_alignment &&
              p.storage_buffer_offset_alignment %
                      c.min_storage_buffer_offset_alignment ==
                  0,
          "Vulkan storage-buffer alignment exceeds baseline");
  require(c.device_local_memory_type,
          "Vulkan device-local memory type is unavailable");
  require(c.host_visible_coherent_memory_type,
          "Vulkan coherent staging memory type is unavailable");
  require(c.device_local_capacity_bytes >= p.device_local_capacity_bytes,
          "Vulkan device-local capacity below baseline");
}

void validate_vulkan_operation_resources(
    const VulkanComputeCapabilitySnapshot &c,
    const VulkanOperationResourceRequirements &r) {
  validate_vulkan_compute_capability(c);
  // BDA modules have no descriptor bindings. The legacy generic Float32
  // layout still requires input, weight and output; physical compatibility
  // separately checks its bias descriptor.
  require((r.storage_buffer_descriptors == 0 ||
           r.storage_buffer_descriptors >= 3) &&
              r.storage_buffer_descriptors <= c.max_per_stage_storage_buffers &&
              r.storage_buffer_descriptors <=
                  c.max_descriptor_set_storage_buffers,
          "Vulkan operation descriptor requirement is invalid");
  require(r.largest_storage_range_bytes != 0 &&
              r.largest_storage_range_bytes <= c.single_storage_buffer_limit(),
          "Vulkan operation storage range exceeds device limit");
  require(r.requested_device_local_bytes != 0 &&
              r.requested_device_local_bytes <= c.device_local_capacity_bytes,
          "Vulkan operation allocation exceeds device capacity");
  require(r.storage_buffer_offset % c.min_storage_buffer_offset_alignment == 0,
          "Vulkan operation storage offset is misaligned");
  require(r.workgroup_invocations != 0 &&
              r.workgroup_invocations <= c.max_workgroup_invocations &&
              r.workgroup_size_x != 0 && r.workgroup_size_y != 0 &&
              r.workgroup_size_z != 0 &&
              r.workgroup_size_x <= c.max_workgroup_size_x &&
              r.workgroup_size_y <= c.max_workgroup_size_y &&
              r.workgroup_size_z <= c.max_workgroup_size_z &&
              exact_workgroup_invocation_count(r),
          "Vulkan operation workgroup shape is invalid");
  require(r.workgroup_count_x != 0 && r.workgroup_count_y != 0 &&
              r.workgroup_count_z != 0 &&
              r.workgroup_count_x <= c.max_workgroup_count_x &&
              r.workgroup_count_y <= c.max_workgroup_count_y &&
              r.workgroup_count_z <= c.max_workgroup_count_z,
          "Vulkan operation dispatch exceeds device limit");
}

} // namespace vulformer
