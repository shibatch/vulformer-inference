#include "transformer_attention_bridge_requirements.hpp"
#include "core/checked/checked.hpp"
#include "execution/vulkan_provider/quantized_vulkan_physical_layout.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace vulformer {
// A bank serves raw GPU projections and the selected CPU boundary. MLA's
// absorbed query/context can be wider than its raw query/expanded output.
PhysicalAttentionBridgeWidths transformer_attention_bridge_layer_widths(
    const TransformerExecutionConfig &config, std::size_t layer) {
  PhysicalAttentionBridgeWidths widths{config.query_projection_width(layer),
                                       config.kv_projection_width(layer),
                                       config.value_projection_width(layer),
                                       config.attention_output_width(layer)};
  if (config.mla_attention) {
    const auto &mla = *config.mla_attention;
    const auto query_width =
        checked::try_add(mla.latent_query_width(), mla.rotary_query_width());
    if (!query_width)
      throw std::overflow_error("MLA CPU query bridge width overflows");
    widths.query = std::max(widths.query, query_width.value());
    widths.context = std::max(widths.context, mla.latent_query_width());
  }
  return widths;
}

PhysicalAttentionBridgePoolGeometry transformer_attention_bridge_geometry(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, std::size_t maximum_batch_members,
    std::size_t maximum_batch_rows, TensorDType activation_dtype) {
  const auto &config = profile.config();
  std::size_t row_stride_alignment = 0;
  std::size_t value_width = 0;
  std::size_t context_width = 0;
  std::size_t query_width = 0;
  bool share_query_context_staging_rows =
      activation_dtype == TensorDType::Float32 && !config.mla_attention;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto widths =
        transformer_attention_bridge_layer_widths(config, layer);
    const auto context_row_bytes = checked::try_multiply(
        config.attention_output_width(layer), sizeof(float));
    if (!context_row_bytes)
      throw std::overflow_error("M19.4 Float32 byte count overflows");
    row_stride_alignment =
        std::gcd(row_stride_alignment, context_row_bytes.value());
    query_width = std::max(query_width, widths.query);
    share_query_context_staging_rows &= widths.query == widths.context;
    value_width = std::max(value_width, widths.value);
    context_width = std::max(context_width, widths.context);
  }
  return {request_slots,
          maximum_batch_members,
          std::max(maximum_rows, maximum_batch_rows),
          query_width,
          config.widest_kv_projection(),
          kQuantizedVulkanResidentArenaAlignment,
          row_stride_alignment,
          activation_dtype,
          value_width,
          context_width,
          share_query_context_staging_rows};
}

PhysicalAttentionBridgePoolGeometry transformer_cpu_return_context_geometry(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, TensorDType activation_dtype) {
  auto geometry = transformer_attention_bridge_geometry(
      profile, request_slots, maximum_rows, 1, maximum_rows, activation_dtype);
  return physical_attention_bridge_context_geometry(geometry);
}

} // namespace vulformer
