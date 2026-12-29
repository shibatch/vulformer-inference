#pragma once

#include "execution/physical_operation/vulkan_compute_profile.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "tensor_handle.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace vulformer {

// Identifies the exact compiled scalar representation used by a Vulkan graph.
enum class VulkanActivationStorageImplementation : std::uint8_t {
  Float32,
  Float16Storage,
  BFloat16Float32Fallback,
  BFloat16Native,
};

// Freezes storage, arithmetic mode, conversion implementation, and device
// facts once so allocation, shader selection, and effective readback agree.
struct VulkanActivationStorageSelection {
  ActivationStorageMode storage = ActivationStorageMode::Float32;
  ComputationMode computation_mode = ComputationMode::Performance;
  VulkanActivationStorageImplementation implementation =
      VulkanActivationStorageImplementation::Float32;
  std::size_t element_bytes = sizeof(float);
  VulkanComputeCapabilitySnapshot capability;

  bool operator==(const VulkanActivationStorageSelection &) const = default;
};

// Carries only the immutable shader-facing portion of a resolved selection;
// prepared operations retain this value without duplicating capability data.
struct VulkanActivationKernelBinding {
  VulkanActivationStorageImplementation input =
      VulkanActivationStorageImplementation::Float32;
  VulkanActivationStorageImplementation output =
      VulkanActivationStorageImplementation::Float32;
  ComputationMode computation_mode = ComputationMode::Performance;
  std::size_t input_element_bytes = sizeof(float);
  std::size_t output_element_bytes = sizeof(float);

  bool operator==(const VulkanActivationKernelBinding &) const = default;
};

// Resolves omitted storage to Float32 and rejects reduced Correctness storage;
// explicit reduced Performance storage still requires device support.
VulkanActivationStorageSelection select_vulkan_activation_storage(
    std::optional<ActivationStorageMode> requested,
    ComputationMode computation_mode,
    const VulkanComputeCapabilitySnapshot &capability);

// Returns the tensor scalar kind retained by the selected activation graph.
TensorDType vulkan_activation_dtype(
    const VulkanActivationStorageSelection &selection) noexcept;

// Recovers the public storage representation from one already-resolved
// shader implementation without repeating device capability selection.
ActivationStorageMode vulkan_activation_storage_mode(
    VulkanActivationStorageImplementation implementation) noexcept;

// Plans an exact selected-width byte range without a hidden Float32 mirror.
std::size_t vulkan_activation_bytes(
    const VulkanActivationStorageSelection &selection, std::size_t elements);

// Builds a one-dimensional descriptor for a selected-width activation range.
TensorDesc vulkan_activation_desc(
    const VulkanActivationStorageSelection &selection, std::size_t elements);

// Binds one producer/consumer pair without permitting an intermediate
// reduced-to-reduced reconstruction or a second capability decision.
VulkanActivationKernelBinding vulkan_activation_kernel_binding(
    const VulkanActivationStorageSelection &input,
    const VulkanActivationStorageSelection &output);

// Binds a uniform activation operation whose input and output retain one mode.
VulkanActivationKernelBinding vulkan_activation_kernel_binding(
    const VulkanActivationStorageSelection &selection);

// Returns the other bit-compatible BF16 shader binding when both compiled
// representations are supported. Tuning and initialization use the same
// alternatives; the tensor storage and computation mode never change.
std::optional<VulkanActivationKernelBinding> alternate_vulkan_bfloat16_binding(
    VulkanActivationKernelBinding binding,
    const VulkanComputeCapabilitySnapshot &capability) noexcept;

// Shared selection and cache identity for typed compiled shader families.
enum class VulkanComputePipelineVariant : std::uint32_t;
std::size_t
activation_shader_index(const VulkanActivationKernelBinding &binding,
                        bool selected_output);
std::span<const std::uint32_t>
activation_shader(const std::array<std::span<const std::uint32_t>, 8> &family,
                  const VulkanActivationKernelBinding &binding, bool uniform,
                  bool selected_output = false);
VulkanComputePipelineVariant
activation_pipeline_variant(const VulkanActivationKernelBinding &binding);

} // namespace vulformer
