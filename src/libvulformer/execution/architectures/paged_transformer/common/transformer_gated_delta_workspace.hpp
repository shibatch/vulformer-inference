#pragma once

#include "execution/physical_operation/compiled_program_contract.hpp"
#include "transformer_gated_delta.hpp"

#include <array>
#include <optional>

namespace vulformer {

enum class TransformerGatedDeltaRegion {
  Qkvz,
  BetaDecay,
  ConvolutionInput,
  ConvolutionOutput,
  Query,
  Key,
  Value,
  Z,
  A,
  B,
  LogDecay,
  Beta,
  Core,
  NormalizedCore,
  GatedOutput,
  Count
};

class TransformerGatedDeltaWorkspace;

// Additional hybrid attention resources, excluding common residual/FFN banks
// and persistent request history. Planning and allocation use this inventory.
class TransformerGatedDeltaWorkspacePlan final
    : public CompiledProgramResourceRequirements {
public:
  TransformerGatedDeltaWorkspacePlan(
      std::size_t rows, const TransformerGatedDeltaGeometry &geometry,
      TensorMemoryKind memory = TensorMemoryKind::HostPageable,
      std::size_t alignment_bytes = alignof(float),
      bool grouped_input = true, bool grouped_gates = true);
  // A shared scratch bank retains the union of actual selected source roles.
  // CPU/Vulkan planning and binding use this same bounded metadata traversal.
  template <class Model>
  static TransformerGatedDeltaWorkspacePlan for_model(
      std::size_t rows, const Model &model,
      TensorMemoryKind memory = TensorMemoryKind::HostPageable,
      std::size_t alignment_bytes = alignof(float)) {
    bool grouped_input = false, grouped_gates = false;
    for (std::size_t layer = 0; layer < model.config().layer_count; ++layer) {
      const auto &g = model.layer(layer).gated_delta;
      if (!g) continue;
      grouped_input |= !g->z_projection_weight.has_value();
      grouped_gates |= !g->decay_projection_weight.has_value();
    }
    return {rows, model.config().gated_delta.value(), memory, alignment_bytes,
            grouped_input, grouped_gates};
  }
  // A physical layer binds its active subset inside the cold model-wide
  // envelope. Preparation does not rescan the model on every layer.
  static TransformerGatedDeltaWorkspacePlan for_layer(
      std::size_t rows, const TransformerGatedDeltaGeometry &geometry,
      const TransformerGatedDeltaLayerParameters &sources,
      TensorMemoryKind memory, std::size_t alignment_bytes) {
    return {rows, geometry, memory, alignment_bytes,
            !sources.z_projection_weight, !sources.decay_projection_weight};
  }
  std::size_t bytes() const noexcept { return bytes_; }
  std::size_t tensor_requirement_count() const noexcept override;
  const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const override;
  // Host convenience preserves the existing CPU owner. Device callers bind
  // their already planned/charged storage and introduce no allocator here.
  TransformerGatedDeltaWorkspace allocate() const;
  TransformerGatedDeltaWorkspace bind(
      std::shared_ptr<TensorStorage> storage) const;
  TransformerGatedDeltaWorkspace bind(const TensorHandle &backing) const;

private:
  std::vector<CompiledProgramTensorRequirement> entries_;
  std::vector<TransformerGatedDeltaRegion> regions_;
  std::size_t bytes_ = 0;
  TensorMemoryKind memory_;
};

class TransformerGatedDeltaWorkspace {
public:
  const ModelExecutionTensorBinding &
  binding(TransformerGatedDeltaRegion region) const;

private:
  friend class TransformerGatedDeltaWorkspacePlan;
  std::array<std::optional<ModelExecutionTensorBinding>,
             static_cast<std::size_t>(TransformerGatedDeltaRegion::Count)>
      bindings_;
};

} // namespace vulformer
