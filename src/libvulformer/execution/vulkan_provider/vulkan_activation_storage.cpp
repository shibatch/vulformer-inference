#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "core/process_fatal.hpp"
#include "vulkan_runtime.hpp"

#include "core/checked/checked.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace vulformer {
namespace {

VulkanFloatControlModuleRequirements
float32_requirements(ComputationMode computation_mode) noexcept {
  const auto f32 =
      vulkan_floating_point_width_bit(VulkanFloatingPointWidth::Float32);
  if (computation_mode == ComputationMode::Performance)
    return {f32, 0, 0, 0};
  return {f32, f32, f32, f32};
}

bool supports_bfloat16_fallback(
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  return capability.storage_buffer_16bit && capability.shader_int16;
}

// Keep a measurement-only way to compare the fallback on a native-capable GPU
// without falsifying the immutable physical-device capability snapshot.
bool force_bfloat16_fallback_for_measurement() noexcept {
  const char *value =
      std::getenv("VULFORMER_DTYPE4B_MEASURE_UINT16_BFLOAT16");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

} // namespace

VulkanActivationStorageSelection select_vulkan_activation_storage(
    std::optional<ActivationStorageMode> requested,
    ComputationMode computation_mode,
    const VulkanComputeCapabilitySnapshot &capability) {
  if ((requested && !valid_activation_storage_mode(*requested)) ||
      !valid_computation_mode(computation_mode))
    throw std::invalid_argument(
        "Vulkan activation-storage/computation-mode selection is invalid");
  const auto storage = requested.value_or(ActivationStorageMode::Float32);
  if (!supported_activation_computation_pair(storage, computation_mode))
    throw std::invalid_argument(
        "Correctness computation mode requires Float32 activation storage");
  if (!capability.shader_float32 ||
      !supports_vulkan_float_controls(capability,
                                      float32_requirements(computation_mode)))
    throw std::invalid_argument(
        "selected Vulkan device cannot satisfy the computation mode");

  VulkanActivationStorageImplementation implementation;
  switch (storage) {
  case ActivationStorageMode::Float32:
    implementation = VulkanActivationStorageImplementation::Float32;
    break;
  case ActivationStorageMode::Float16:
    if (!capability.storage_buffer_16bit || !capability.float16)
      throw std::invalid_argument(
          "selected Vulkan device lacks Float16 activation storage");
    implementation = VulkanActivationStorageImplementation::Float16Storage;
    break;
  case ActivationStorageMode::BFloat16:
    if (capability.storage_buffer_16bit && capability.bfloat16 &&
        !force_bfloat16_fallback_for_measurement()) {
      implementation = VulkanActivationStorageImplementation::BFloat16Native;
    } else if (supports_bfloat16_fallback(capability)) {
      implementation =
          VulkanActivationStorageImplementation::BFloat16Float32Fallback;
    } else {
      throw std::invalid_argument(
          "selected Vulkan device lacks BFloat16 activation storage");
    }
    break;
  }
  return {storage, computation_mode, implementation,
          storage == ActivationStorageMode::Float32 ? sizeof(float)
                                                    : sizeof(std::uint16_t),
          capability};
}

TensorDType vulkan_activation_dtype(
    const VulkanActivationStorageSelection &selection) noexcept {
  try {
    return activation_tensor_dtype(selection.storage);
  } catch (...) {
    ::vulformer::process_fatal_invariant("vulkan activation storage invariant");
  }
}

ActivationStorageMode vulkan_activation_storage_mode(
    VulkanActivationStorageImplementation implementation) noexcept {
  switch (implementation) {
  case VulkanActivationStorageImplementation::Float32:
    return ActivationStorageMode::Float32;
  case VulkanActivationStorageImplementation::Float16Storage:
    return ActivationStorageMode::Float16;
  case VulkanActivationStorageImplementation::BFloat16Native:
  case VulkanActivationStorageImplementation::BFloat16Float32Fallback:
    return ActivationStorageMode::BFloat16;
  }
  ::vulformer::process_fatal_invariant("vulkan activation storage invariant");
}

std::size_t vulkan_activation_bytes(
    const VulkanActivationStorageSelection &selection, std::size_t elements) {
  const auto bytes = checked::try_multiply(elements, selection.element_bytes);
  if (!bytes)
    throw std::overflow_error("Vulkan activation byte count overflows");
  return bytes.value();
}

TensorDesc vulkan_activation_desc(
    const VulkanActivationStorageSelection &selection, std::size_t elements) {
  const auto represented = checked::try_narrow<std::int64_t>(elements);
  if (!represented)
    throw std::overflow_error("Vulkan activation element count overflows");
  return TensorDesc(vulkan_activation_dtype(selection), {represented.value()});
}

VulkanActivationKernelBinding vulkan_activation_kernel_binding(
    const VulkanActivationStorageSelection &input,
    const VulkanActivationStorageSelection &output) {
  if (input.computation_mode != output.computation_mode)
    throw std::invalid_argument(
        "Vulkan activation binding computation modes differ");
  return {input.implementation, output.implementation,
          input.computation_mode,
          input.element_bytes, output.element_bytes};
}

VulkanActivationKernelBinding vulkan_activation_kernel_binding(
    const VulkanActivationStorageSelection &selection) {
  return vulkan_activation_kernel_binding(selection, selection);
}

std::optional<VulkanActivationKernelBinding> alternate_vulkan_bfloat16_binding(
    VulkanActivationKernelBinding binding,
    const VulkanComputeCapabilitySnapshot &capability) noexcept {
  if (!capability.storage_buffer_16bit || !capability.bfloat16 ||
      !capability.shader_int16)
    return std::nullopt;
  const auto replace = [](VulkanActivationStorageImplementation value) {
    return value == VulkanActivationStorageImplementation::BFloat16Native
               ? VulkanActivationStorageImplementation::BFloat16Float32Fallback
           : value == VulkanActivationStorageImplementation::BFloat16Float32Fallback
               ? VulkanActivationStorageImplementation::BFloat16Native
               : value;
  };
  const auto original = binding;
  binding.input = replace(binding.input);
  binding.output = replace(binding.output);
  return binding == original ? std::nullopt : std::optional{binding};
}

std::size_t
activation_shader_index(const VulkanActivationKernelBinding &binding,
                        bool selected_output) {
  const auto computation_mode =
      static_cast<std::size_t>(binding.computation_mode);
  const auto storage = static_cast<std::size_t>(
      selected_output ? binding.output : binding.input);
  if (computation_mode > 1 || storage > 3)
    throw std::invalid_argument("invalid Vulkan activation shader binding");
  return computation_mode * 4 + storage;
}

std::span<const std::uint32_t>
activation_shader(const std::array<std::span<const std::uint32_t>, 8> &family,
                  const VulkanActivationKernelBinding &binding, bool uniform,
                  bool selected_output) {
  if ((uniform && binding.input != binding.output) ||
      (!uniform && !selected_output &&
       binding.output != VulkanActivationStorageImplementation::Float32) ||
      (!uniform && selected_output &&
       binding.input != VulkanActivationStorageImplementation::Float32))
    throw std::invalid_argument("Vulkan activation shader I/O is invalid");
  return family.at(activation_shader_index(binding, selected_output));
}

#ifdef VULFORMER_ENABLE_VULKAN
VulkanComputePipelineVariant
activation_pipeline_variant(const VulkanActivationKernelBinding &binding) {
  const auto input = static_cast<std::uint32_t>(binding.input);
  const auto output = static_cast<std::uint32_t>(binding.output);
  const auto computation_mode =
      static_cast<std::uint32_t>(binding.computation_mode);
  if (input > 3 || output > 3 || computation_mode > 1)
    throw std::invalid_argument("invalid Vulkan activation pipeline binding");
  return static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(
          VulkanComputePipelineVariant::ActivationBegin) +
      computation_mode * 16 + input * 4 + output);
}

#endif

} // namespace vulformer
