#pragma once
#ifdef VULFORMER_ENABLE_VULKAN
#include "tensor_arena.hpp"
#include "transformer_vulkan_execution_profile.hpp"
#include <vector>

namespace vulformer {
class VulkanRuntime;

// One routed cohort retains its banks until projection/scatter completion.
struct TransformerRoutedWorkspace {
  TensorHandle device_input;
  TensorHandle device_output;
  TensorHandle float32_device_input;
  TensorHandle float32_device_output;
  TensorHandle packed_input;
  TensorHandle packed_output;
  TensorHandle selected_cpu_input;
  TensorHandle selected_cpu_output;
  TensorHandle transfer_staging;
  std::size_t transfer_output_offset_elements = 0;
};

// Resolves only FFN projection ranges. Vocabulary and attention geometry have
// no consumer in this workspace. Capacity and realization share one inventory.
class TransformerRoutedWorkspacePlan {
public:
  TransformerRoutedWorkspacePlan(const TransformerExecutionConfig &config,
                                 bool packed_experts, std::size_t rows,
                                 std::size_t banks,
                                 bool concurrent_selected_cpu_expert = false);
  std::size_t bank_count() const noexcept { return banks_; }
  void append_device_layout(TensorArenaLayout &layout) const;
  std::size_t host_bytes() const;
  std::size_t staging_bytes() const;
  std::size_t
  selected_device_heap_staging_bytes(const VulkanRuntime &runtime) const;
  TransformerRoutedWorkspace allocate_bank(TensorArena &arena,
                                           VulkanRuntime &runtime) const;

private:
  struct Resource {
    TensorDesc desc;
    TensorMemoryKind memory;
    const char *label;
    TensorHandle TransformerRoutedWorkspace::*destination;
  };
  std::size_t bytes(TensorMemoryKind memory) const;
  std::vector<Resource> resources_;
  std::size_t banks_ = 0;
  std::size_t transfer_output_offset_elements_ = 0;
};
} // namespace vulformer
#endif
