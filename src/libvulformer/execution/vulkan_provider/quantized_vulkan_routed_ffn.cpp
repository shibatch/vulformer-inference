#include "execution/vulkan_provider/quantized_vulkan_routed_ffn.hpp"
#include "core/checked/checked.hpp"
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t product(std::size_t left, std::size_t right) {
  const auto value = checked::try_multiply(left, right);
  if (!value)
    throw std::overflow_error("packed routed FFN extent overflows");
  return value.value();
}

// Borrow only the live prefix; padding or a larger reusable workspace is not a
// semantic dependency and must not enlarge the enclosing graph's root ranges.
VulkanBufferSlice prefix(VulkanBufferSlice range, std::size_t bytes) {
  if (bytes > range.size_bytes)
    throw std::invalid_argument("packed routed FFN workspace is too short");
  range.size_bytes = bytes;
  return range;
}

VulkanBufferSlice floats(VulkanBufferSlice range, std::size_t elements) {
  return prefix(std::move(range), product(elements, sizeof(float)));
}

} // namespace

PreparedQuantizedVulkanRoutedFfn
prepare_quantized_vulkan_routed_ffn(const QuantizedVulkanRoutedFfnSpec &spec) {
  const auto &routes = spec.routes;
  const auto rows = routes.rows, hidden = routes.hidden_width;
  if (!spec.runtime || !spec.gate || !*spec.gate || !spec.down || !*spec.down)
    throw std::invalid_argument("packed routed FFN atlas is absent");
  const auto intermediate = spec.down->logical_k();
  const auto combined_width = product(intermediate, 2);
  const bool split = spec.up != nullptr;
  if ((split &&
       (!*spec.up || spec.interleaved || spec.up->logical_k() != hidden ||
        spec.up->logical_n() != intermediate ||
        spec.up->expert_count() != routes.expert_count)) ||
      spec.gate->logical_k() != hidden ||
      spec.gate->logical_n() != (split ? intermediate : combined_width) ||
      spec.down->logical_n() != hidden ||
      spec.gate->expert_count() != routes.expert_count ||
      spec.down->expert_count() != routes.expert_count)
    throw std::invalid_argument("packed routed FFN atlas geometry mismatch");
  const auto choices = product(rows, routes.active_expert_count);
  const auto ids =
      prefix(routes.selected_experts, product(choices, sizeof(std::uint32_t)));
  // Routing produces F32 probabilities, while every expert intermediate keeps
  // the source's selected activation representation.
  const VulkanActivationKernelBinding activation{
      routes.activation.input, routes.activation.input,
      routes.activation.computation_mode, routes.activation.input_element_bytes,
      routes.activation.input_element_bytes};
  const auto retained = [&](VulkanBufferSlice range, std::size_t elements) {
    return prefix(std::move(range),
                  product(elements, activation.input_element_bytes));
  };
  const auto input = retained(spec.expert_input, product(rows, hidden));
  const auto combined =
      retained(spec.combined, product(choices, combined_width));
  const auto products = retained(spec.products, product(choices, intermediate));
  const auto contributions =
      retained(spec.contributions, product(choices, hidden));
  // The existing converted-input ABI consumes F32. Reduced storage keeps the
  // canonical floating decoder until a typed conversion consumer is qualified.
  const bool integer_input =
      spec.allow_integer_input &&
      activation.input == VulkanActivationStorageImplementation::Float32;
  const auto &correlations = spec.correlations;
  const auto current_frame = [&](auto member) -> const VulkanBufferSlice * {
    const auto &frame = spec.invocation_frames.*member;
    return frame ? &*frame : nullptr;
  };
  const auto current_root = [&](auto member) -> std::optional<VulkanBufferSlice> {
    return current_frame(member)
               ? spec.invocation_root : std::nullopt;
  };
  PreparedQuantizedVulkanRoutedFfn result;
  auto route_spec = routes;
  if (routes.activation.output ==
          VulkanActivationStorageImplementation::Float32 &&
      (routes.activation.input ==
           VulkanActivationStorageImplementation::Float32 ||
       routes.activation.computation_mode == ComputationMode::Performance)) {


    route_spec.invocation_root = current_root(
        &QuantizedVulkanRoutedFfnInvocationFrames::route_select);
  }
  result.packed_route_select = prepare_single_gpu_float32_expert_routes(
      route_spec,
      current_frame(&QuantizedVulkanRoutedFfnInvocationFrames::route_select));
  const bool gate_int16 =
      integer_input &&
      supports_quantized_vulkan_grouped_int16(*spec.runtime, *spec.gate,
                                              activation.computation_mode);
  const bool up_int16 =
      integer_input && split &&
      supports_quantized_vulkan_grouped_int16(*spec.runtime, *spec.up,
                                              activation.computation_mode);
  const bool down_int16 =
      integer_input &&
      supports_quantized_vulkan_grouped_int16(*spec.runtime, *spec.down,
                                              activation.computation_mode);
  const QuantizedVulkanRoutedFfnPlan plan{split,
                                          gate_int16,
                                          up_int16,
                                          down_int16,
                                          spec.row_map.has_value(),
                                          split ? spec.up->payload_count() : 0};
  const auto row_map = plan.row_map() ? spec.row_map : std::nullopt;
  if (row_map)
    result.packed_row_map = prepare_quantized_vulkan_expert_row_map(
        spec.runtime, ids, *row_map, choices, routes.expert_count,
        correlations.row_map,
        current_frame(&QuantizedVulkanRoutedFfnInvocationFrames::row_map),
        current_root(&QuantizedVulkanRoutedFfnInvocationFrames::row_map));

  // Resolve conversion only for actual integer-input consumers. Gate and up
  // read the same input generation even when their retained codecs differ;
  // both can borrow one conversion bank before down reuses it later.
  std::optional<VulkanBufferSlice> gate_converted;
  if (plan.gate_conversion()) {
    gate_converted =
        prefix(spec.converted_input,
               quantized_vulkan_int16_input_scratch_layout(rows, hidden).bytes);
    result.packed_gate_up_conversion =
        prepare_quantized_vulkan_int16_input_conversion(
            spec.runtime, input, *gate_converted, rows, hidden, hidden,
            correlations.gate_conversion,
            current_frame(
                &QuantizedVulkanRoutedFfnInvocationFrames::gate_conversion),
            current_root(
                &QuantizedVulkanRoutedFfnInvocationFrames::gate_conversion));
  }
  result.packed_gate_up = prepare_quantized_vulkan_grouped_expert_gemm(
      {spec.runtime, spec.gate, input, ids, combined, rows,
       routes.active_expert_count, hidden, combined_width, correlations.gate_up,
       activation, gate_int16 ? gate_converted : std::nullopt,
       gate_int16 ? row_map : std::nullopt, 0,
       current_root(&QuantizedVulkanRoutedFfnInvocationFrames::gate_up)},
      current_frame(&QuantizedVulkanRoutedFfnInvocationFrames::gate_up));
  if (plan.separate_up)
    result.packed_up = prepare_quantized_vulkan_grouped_expert_gemm(
        {spec.runtime, spec.up, input, ids, combined, rows,
         routes.active_expert_count, hidden, combined_width, correlations.up,
         activation, up_int16 ? gate_converted : std::nullopt,
         up_int16 ? row_map : std::nullopt, intermediate,
         current_root(&QuantizedVulkanRoutedFfnInvocationFrames::up)},
        current_frame(&QuantizedVulkanRoutedFfnInvocationFrames::up));
  result.packed_gate_activation =
      prepare_single_gpu_float32_grouped_gate_activation(
          {combined, products, choices, intermediate, combined_width,
           intermediate, spec.activation_kind, spec.activation_limit,
           correlations.gate_activation, activation, spec.interleaved,
           current_root(
               &QuantizedVulkanRoutedFfnInvocationFrames::gate_activation)},
          current_frame(
              &QuantizedVulkanRoutedFfnInvocationFrames::gate_activation));
  std::optional<VulkanBufferSlice> down_converted;
  if (plan.down_int16) {
    down_converted = prefix(
        spec.converted_input,
        quantized_vulkan_int16_input_scratch_layout(choices, intermediate)
            .bytes);
    result.packed_down_conversion =
        prepare_quantized_vulkan_int16_input_conversion(
            spec.runtime, products, *down_converted, choices, intermediate,
            intermediate, correlations.down_conversion,
            current_frame(
                &QuantizedVulkanRoutedFfnInvocationFrames::down_conversion),
            current_root(
                &QuantizedVulkanRoutedFfnInvocationFrames::down_conversion));
  }
  // Each selected choice already has its own product row at the down stage.
  result.packed_down = prepare_quantized_vulkan_grouped_expert_gemm(
      {spec.runtime, spec.down, products, ids, contributions, choices, 1,
       intermediate, hidden, correlations.down, activation, down_converted,
       down_int16 ? row_map : std::nullopt, 0,
       current_root(&QuantizedVulkanRoutedFfnInvocationFrames::down)},
      current_frame(&QuantizedVulkanRoutedFfnInvocationFrames::down));
  result.packed_merge = prepare_single_gpu_float32_expert_contribution_merge(
      {contributions, floats(routes.selected_weights, choices),
       floats(spec.output, product(rows, hidden)), rows, hidden,
       routes.active_expert_count, correlations.merge, routes.activation,
       current_root(&QuantizedVulkanRoutedFfnInvocationFrames::merge)},
      current_frame(&QuantizedVulkanRoutedFfnInvocationFrames::merge));
  return result;
}

} // namespace vulformer
