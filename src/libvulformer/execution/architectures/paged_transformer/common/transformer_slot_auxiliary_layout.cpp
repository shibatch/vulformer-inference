#include "transformer_slot_auxiliary_layout.hpp"

namespace vulformer {
TransformerSlotAuxiliaryLayout::TransformerSlotAuxiliaryLayout(
    const TransformerVulkanExecutionProfile &profile,
    TransformerSlotAuxiliaryGeometry geometry,
    std::shared_ptr<const TransformerDecodeWorkspaceLayout> decode_layout)
    : alignment_(geometry.alignment_bytes) {
  if (geometry.context_banks) {
    context_geometry = transformer_cpu_return_context_geometry(
        profile, geometry.context_banks, geometry.maximum_rows,
        geometry.activation_dtype);
    context_limits = plan_physical_attention_bridge_pool(context_geometry);
    if (geometry.pooled_bridge)
      context = append(context_limits.device_bytes);
  }
  if (geometry.input_banks) {
    input_geometry = transformer_attention_bridge_geometry(
        profile, geometry.input_banks, geometry.maximum_rows,
        geometry.maximum_batch_members, geometry.maximum_batch_rows,
        geometry.activation_dtype);
    input_limits = plan_physical_attention_bridge_pool(input_geometry);
    if (geometry.pooled_bridge)
      input = append(input_limits.device_bytes);
  }
  if (decode_layout) {
    TensorArenaLayout decode_arena;
    decode_layout->append_device_layout(decode_arena);
    decode = append(decode_arena.bytes());
  }
}

TransformerSlotAuxiliaryLayout::Region
TransformerSlotAuxiliaryLayout::append(std::size_t bytes) {
  return {layout_.append_bytes(bytes, alignment_), bytes};
}
} // namespace vulformer
