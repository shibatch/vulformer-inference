#pragma once
#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/quantized_vulkan_gemm.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"

namespace vulformer {

// Caller-owned diagnostic associations; preparation never manufactures request,
// scheduler or completion authority for the composed operation.
struct QuantizedVulkanRoutedFfnCorrelations {
  VulkanDispatchCorrelation row_map, gate_conversion, gate_up, gate_activation;
  VulkanDispatchCorrelation down_conversion, down, merge;
  VulkanDispatchCorrelation up;
};

// Distinct frames are required while the composed stage commands coexist.
// Absent frames preserve the ordinary native binding for that stage.
struct QuantizedVulkanRoutedFfnInvocationFrames {
  std::optional<VulkanBufferSlice> route_select;
  std::optional<VulkanBufferSlice> row_map, gate_conversion, gate_up, up;
  std::optional<VulkanBufferSlice> gate_activation, down_conversion, down;
  std::optional<VulkanBufferSlice> merge;
};

// The caller's workspace owner retains these ranges through the covering fence.
// Converted input is reused only after gate/up has consumed its previous value.
// Expert intermediates keep the route input storage; ordered output is F32
// until its source-defined normalization or residual consumer.
struct QuantizedVulkanRoutedFfnSpec {
  std::shared_ptr<VulkanRuntime> runtime;
  SingleGpuFloat32ExpertRouteSelectSpec routes;
  // Combined gate/up unless a separate up atlas is supplied below.
  const QuantizedVulkanGroupedExpertAtlas *gate = nullptr;
  const QuantizedVulkanGroupedExpertAtlas *down = nullptr;
  VulkanBufferSlice expert_input, combined, products, converted_input;
  VulkanBufferSlice contributions, output;
  std::optional<VulkanBufferSlice> row_map;
  SingleGpuFloat32GatedActivationKind activation_kind =
      SingleGpuFloat32GatedActivationKind::SiluMultiply;
  float activation_limit = 0.0f;
  bool interleaved = false;
  QuantizedVulkanRoutedFfnCorrelations correlations;
  // Separate projections preserve independent codecs; both write the same
  // concatenated choice row before its canonical activation consumer.
  const QuantizedVulkanGroupedExpertAtlas *up = nullptr;
  bool allow_integer_input = true;
  QuantizedVulkanRoutedFfnInvocationFrames invocation_frames;
  std::optional<VulkanBufferSlice> invocation_root;
};

// One stage inventory for both a selected physical FFN and its pre-device
// capacity envelope. A caller supplies actual consumer capabilities; scalar
// projections never request an integer conversion or map consumer.
struct QuantizedVulkanRoutedFfnPlan {
  bool separate_up = false;
  bool gate_int16 = false, up_int16 = false, down_int16 = false;
  bool row_map_available = false;
  std::size_t up_payloads = 0;

  bool gate_conversion() const noexcept { return gate_int16 || up_int16; }
  bool row_map() const noexcept {
    return row_map_available && (gate_conversion() || down_int16);
  }
  std::size_t conversion_dispatches() const noexcept {
    return static_cast<std::size_t>(gate_conversion()) + down_int16;
  }
  std::size_t projection_dispatches() const noexcept {
    return 2 + static_cast<std::size_t>(separate_up);
  }
  std::size_t auxiliary_descriptors() const noexcept {
    return 2 * conversion_dispatches() +
           (row_map() ? 2 + static_cast<std::size_t>(gate_int16) +
                            static_cast<std::size_t>(up_int16) + down_int16
                      : 0);
  }
  std::size_t up_descriptors() const noexcept {
    // Input, bias-or-input alias, output, route IDs and immutable offsets,
    // followed by the source's actual payload inventory. Map is above.
    return separate_up ? 5 + up_payloads : 0;
  }
};

// One canonical packed FFN composition. The enclosing graph records route
// selection, optional row map/conversion, gate/up, activation, optional down
// conversion, down, then ordered merge. Dispatch owners retain all descriptors;
// the enclosing graph owns submission, cancellation and result publication.
struct PreparedQuantizedVulkanRoutedFfn {
  PreparedSingleGpuFloat32Dispatch packed_route_select;
  PreparedSingleGpuFloat32Dispatch packed_row_map;
  PreparedSingleGpuFloat32Dispatch packed_gate_up_conversion;
  PreparedSingleGpuFloat32Dispatch packed_gate_up;
  PreparedSingleGpuFloat32Dispatch packed_up;
  PreparedSingleGpuFloat32Dispatch packed_gate_activation;
  PreparedSingleGpuFloat32Dispatch packed_down_conversion;
  PreparedSingleGpuFloat32Dispatch packed_down;
  PreparedSingleGpuFloat32Dispatch packed_merge;
};

PreparedQuantizedVulkanRoutedFfn
prepare_quantized_vulkan_routed_ffn(const QuantizedVulkanRoutedFfnSpec &spec);

} // namespace vulformer
#endif
