#pragma once

#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "execution/physical_operation/compiled_program_contract.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "tensor_arena.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace vulformer {

struct CpuRoutedWorkspaceShape {
  std::size_t rows, hidden, intermediate, experts, selected;
  bool shared_gate = false;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  CpuExpertContributionOrder contribution_order =
      CpuExpertContributionOrder::ExpertId;
};

// One expert is projected at a time, with all selected request rows batched.
// Its input, gate/up, product and output banks are reused after each completed
// projection/scatter. Routes and the F32 sum span all experts; only
// slot-ordered consumers also retain selected outputs in the chosen activation
// format.
enum class CpuRoutedRegion {
  Router,
  Input,
  GateUp,
  Gate,
  Up,
  Product,
  ExpertOutput,
  SelectedContributions,
  Merged,
  SharedGate,
  Probabilities,
  Weights,
  Count
};

class CpuRoutedWorkspace;

// The same selected declaration inventory determines admission and allocation.
// The E04 query borrows these declarations; this CPU owner must outlive every
// query/reference. It owns no model-family, Vulkan or request-lifecycle policy.
class CpuRoutedWorkspacePlan : public CompiledProgramResourceRequirements {
public:
  explicit CpuRoutedWorkspacePlan(CpuRoutedWorkspaceShape shape);
  // Admission uses Float32-equivalent capacity, including descriptor padding.
  std::size_t float_elements() const noexcept {
    return bytes_ / sizeof(float) + (bytes_ % sizeof(float) != 0);
  }
  std::size_t bytes() const noexcept { return bytes_; }
  std::size_t activation_elements() const noexcept {
    return activation_elements_;
  }
  std::size_t float32_elements() const noexcept { return float32_elements_; }
  std::size_t selection_capacity() const noexcept {
    return selection_capacity_;
  }
  std::size_t tensor_requirement_count() const noexcept override;
  const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const override;
  CpuRoutedWorkspace allocate() const;

private:
  struct Entry {
    CpuRoutedRegion region;
    CompiledProgramTensorRequirement requirement;
  };
  CpuRoutedWorkspaceShape shape_;
  std::vector<Entry> entries_;
  std::size_t bytes_ = 0;
  std::size_t selection_capacity_ = 0;
  std::size_t activation_elements_ = 0, float32_elements_ = 0;
};

class CpuRoutedWorkspace {
public:
  const ModelExecutionTensorBinding &binding(CpuRoutedRegion region) const;
  // Projection preparation consumes only the exact gathered prefix, so a
  // shorter selected group does not expose uninitialized trailing rows.
  ModelExecutionTensorBinding prefix(CpuRoutedRegion region, std::size_t rows,
                                     bool input) const;
  std::vector<std::size_t> selected_ids, expert_order, selected_rows,
      selected_slots;

private:
  friend class CpuRoutedWorkspacePlan;
  std::array<std::optional<ModelExecutionTensorBinding>,
             static_cast<std::size_t>(CpuRoutedRegion::Count)>
      bindings_;
};

} // namespace vulformer
