#pragma once

#include "transformer_attention_bridge_requirements.hpp"
#include "transformer_decode_workspace_layout.hpp"
#include <cstddef>
#include <memory>

namespace vulformer {
// Already selected group and memory facts. Bootstrap input banks can have
// separate backing; an appended group supplies its own input/context counts.
struct TransformerSlotAuxiliaryGeometry {
  std::size_t context_banks = 0;
  std::size_t input_banks = 0;
  std::size_t maximum_rows = 0;
  std::size_t maximum_batch_members = 0;
  std::size_t maximum_batch_rows = 0;
  std::size_t alignment_bytes = 0;
  TensorDType activation_dtype = TensorDType::Float32;
  bool pooled_bridge = true;
};

// Native selected stable group layout. Physical owners allocate/apply these
// ranges; resolving them grants no storage and chooses no placement.
class TransformerSlotAuxiliaryLayout {
public:
  struct Region {
    std::size_t offset = 0, bytes = 0;
  };
  TransformerSlotAuxiliaryLayout(
      const TransformerVulkanExecutionProfile &profile,
      TransformerSlotAuxiliaryGeometry geometry,
      std::shared_ptr<const TransformerDecodeWorkspaceLayout> decode_layout);
  std::size_t device_bytes() const noexcept { return layout_.bytes(); }
  std::size_t alignment_bytes() const noexcept { return alignment_; }
  PhysicalAttentionBridgePoolGeometry context_geometry, input_geometry;
  PhysicalAttentionBridgePoolLimits context_limits, input_limits;
  Region context, input, decode;

private:
  Region append(std::size_t bytes);
  std::size_t alignment_;
  TensorArenaLayout layout_;
};
} // namespace vulformer
