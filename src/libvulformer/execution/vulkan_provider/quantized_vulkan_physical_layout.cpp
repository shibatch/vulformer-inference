#include "quantized_vulkan_physical_layout.hpp"
#include "core/checked/checked.hpp"
#include "execution/model_instance/packed_gguf_weight_binding.hpp"
#include <cstdint>
#include <stdexcept>

namespace vulformer {
// Returns the one block-32 INT16 consumer owned by each supported packed
// format; callers do not infer contiguous enum values.
std::optional<VulkanKernelId> quantized_vulkan_int16_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  switch (format) {
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_0:
    return VulkanKernelId::QuantizedQ5_0Int16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ8_0:
    return VulkanKernelId::QuantizedQ8_0Int16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_0:
    return VulkanKernelId::QuantizedQ4_0Int16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_1:
    return VulkanKernelId::QuantizedQ5_1Int16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ6_K:
    return VulkanKernelId::QuantizedQ6_KInt16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ4_K:
    return VulkanKernelId::QuantizedQ4_KInt16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ3_K:
    return VulkanKernelId::QuantizedQ3_KInt16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufQ5_K:
    return VulkanKernelId::QuantizedQ5_KInt16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::Mxfp4:
    return VulkanKernelId::QuantizedMxfp4Int16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL:
    return VulkanKernelId::QuantizedIQ4_NLInt16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS:
    return VulkanKernelId::QuantizedIQ4_XSInt16InputDirect;
  case QuantizedVulkanKernelPhysicalFormat::GgufF16:
  case QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette:
  case QuantizedVulkanKernelPhysicalFormat::RetainedFloat32:
  case QuantizedVulkanKernelPhysicalFormat::RetainedBf16:
    break;
  }
  return std::nullopt;
}

QuantizedVulkanKernelPhysicalFormat
quantized_vulkan_kernel_physical_format(PackedGgufWeightFormat format) {
  switch (format) {
  case PackedGgufWeightFormat::F16:
    return QuantizedVulkanKernelPhysicalFormat::GgufF16;
  case PackedGgufWeightFormat::Q4_0:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ4_0;
  case PackedGgufWeightFormat::Q5_1:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ5_1;
  case PackedGgufWeightFormat::Q5_0:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ5_0;
  case PackedGgufWeightFormat::Q8_0:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ8_0;
  case PackedGgufWeightFormat::Q4_K:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ4_K;
  case PackedGgufWeightFormat::Q3_K:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ3_K;
  case PackedGgufWeightFormat::IQ4_NL:
    return QuantizedVulkanKernelPhysicalFormat::GgufIQ4_NL;
  case PackedGgufWeightFormat::IQ4_XS:
    return QuantizedVulkanKernelPhysicalFormat::GgufIQ4_XS;
  case PackedGgufWeightFormat::Q5_K:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ5_K;
  case PackedGgufWeightFormat::Q6_K:
    return QuantizedVulkanKernelPhysicalFormat::GgufQ6_K;
  case PackedGgufWeightFormat::InternalFourBitPalette:
    return QuantizedVulkanKernelPhysicalFormat::InternalFourBitPalette;
  }
  throw std::invalid_argument("unknown Q3 packed physical format");
}

bool quantized_vulkan_has_int16_input(PackedGgufWeightFormat format) {
  return quantized_vulkan_int16_kernel_id(
             quantized_vulkan_kernel_physical_format(format))
      .has_value();
}

// Only register candidates read a converted activation. A new matrix-only
// family must not inflate the workspace estimate for a mixed model.
bool quantized_vulkan_has_wide_int16_input(PackedGgufWeightFormat format) {
  for (const auto &entry : packed_prefill_kernels(
           quantized_vulkan_kernel_physical_format(format)))
    if (entry.uses_converted_input())
      return true;
  return false;
}

QuantizedVulkanExpertRowMapLayout
quantized_vulkan_expert_row_map_layout(std::size_t choices) {
  if (!choices)
    throw std::invalid_argument("expert row map requires choices");
  const auto words = checked::try_multiply(
      choices, QuantizedVulkanExpertRowMapLayout::record_words);
  if (!words)
    throw std::overflow_error("expert row map extent overflows");
  if (!checked::try_narrow<std::uint32_t>(words.value()))
    throw std::overflow_error("expert row map exceeds shader range");
  const auto bytes =
      checked::try_multiply(words.value(), sizeof(std::uint32_t));
  if (!bytes)
    throw std::overflow_error("expert row map bytes overflow");
  return {choices, bytes.value()};
}
} // namespace vulformer
