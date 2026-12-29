#pragma once

#include "execution/physical_operation/compiled_program_contract.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "transformer_mla_geometry.hpp"

#include <array>
#include <optional>
#include <vector>

namespace vulformer {

enum class TransformerMlaCpuRegion {
  RawQuery,
  RawKv,
  QueryIngress,
  RotaryQuery,
  LatentQuery,
  HeadInput,
  HeadOutput,
  Count
};

class TransformerMlaCpuWorkspace;

// One CPU step reuses these projection banks after acknowledged head/layer
// completion. Compact attention operands remain with the common layer owner;
// this inventory contains only additional projection and rearrangement work.
class TransformerMlaCpuWorkspacePlan
    : public CompiledProgramResourceRequirements {
public:
  TransformerMlaCpuWorkspacePlan(
      std::size_t rows, const TransformerMlaAttentionGeometry &geometry,
      bool retain_absorbed_query = true);
  std::size_t bytes() const noexcept { return bytes_; }
  std::size_t float_elements() const noexcept { return bytes_ / sizeof(float); }
  std::size_t tensor_requirement_count() const noexcept override;
  const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const override;
  TransformerMlaCpuWorkspace allocate() const;

private:
  struct Entry {
    TransformerMlaCpuRegion region;
    CompiledProgramTensorRequirement requirement;
  };
  std::vector<Entry> entries_;
  std::size_t rows_, bytes_ = 0;
};

class TransformerMlaCpuWorkspace {
public:
  const ModelExecutionTensorBinding &
  binding(TransformerMlaCpuRegion region) const;
  // The settled head bank is repacked contiguously for the next projection;
  // a narrower view has no padding between logical rows.
  ModelExecutionTensorBinding head_input(std::size_t width) const;
  ModelExecutionTensorBinding head_output(std::size_t width) const;

private:
  friend class TransformerMlaCpuWorkspacePlan;
  ModelExecutionTensorBinding head_view(TransformerMlaCpuRegion region,
                                        std::size_t width) const;
  std::size_t rows_ = 0;
  std::array<std::optional<ModelExecutionTensorBinding>,
             static_cast<std::size_t>(TransformerMlaCpuRegion::Count)>
      bindings_;
};

} // namespace vulformer
