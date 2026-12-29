#pragma once

#include "execution/physical_operation/compiled_program_contract.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <array>
#include <optional>
#include <vector>

namespace vulformer {

enum class CpuPleRegion {
  TokenEmbedding,
  ProjectionRaw,
  ProjectionScaled,
  ProjectionNormalized,
  Conditioning,
  BeforeTail,
  Gate,
  ActivatedGate,
  GatedInput,
  Projected,
  PostNorm,
  ResidualSum,
  UnroundedEmbeddingRow,
  UnroundedProjectionRow,
  Count
};

class CpuPleWorkspace;

// A selected CPU step owns conditioning for all its layers and one tail bank.
// Acknowledged layer completion permits tail reuse; concurrent steps allocate
// independent banks. Admission and allocation consume these same declarations.
class CpuPleWorkspacePlan : public CompiledProgramResourceRequirements {
public:
  CpuPleWorkspacePlan(std::size_t rows, std::size_t layers, std::size_t hidden,
                      std::size_t ple, ActivationStorageMode storage,
                      bool final_store_only = false);
  std::size_t bytes() const noexcept { return bytes_; }
  std::size_t activation_elements() const noexcept { return elements_; }
  std::size_t float32_elements() const noexcept { return float32_elements_; }
  std::size_t float_elements() const noexcept {
    return bytes_ / sizeof(float) + (bytes_ % sizeof(float) != 0);
  }
  std::size_t tensor_requirement_count() const noexcept override;
  const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const override;
  CpuPleWorkspace allocate() const;

private:
  struct Entry {
    CpuPleRegion region;
    CompiledProgramTensorRequirement requirement;
  };
  std::vector<Entry> entries_;
  std::size_t bytes_ = 0;
  std::size_t elements_ = 0, float32_elements_ = 0;
};

class CpuPleWorkspace {
public:
  const ModelExecutionTensorBinding &binding(CpuPleRegion region) const;

private:
  friend class CpuPleWorkspacePlan;
  std::array<std::optional<ModelExecutionTensorBinding>,
             static_cast<std::size_t>(CpuPleRegion::Count)>
      bindings_;
};

} // namespace vulformer
