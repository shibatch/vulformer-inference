#pragma once

#include "execution/vulkan_provider/vulkan_expert_batch.hpp"
#include "tensor_arena.hpp"
#include "transformer_vulkan_execution_profile.hpp"
#include <cstddef>
#include <optional>

namespace vulformer {
// Maximum simultaneously retained projection stages, not model layer count.
std::size_t
transformer_projection_stage_count(const TransformerExecutionConfig &config);

std::size_t transformer_packed_projection_scratch_operations(
    const TransformerVulkanExecutionProfile &profile, std::size_t lanes,
    std::size_t maximum_rows, std::size_t maximum_batch_rows);

// Metadata authority and conversion storage have different lifetimes. This
// inventory preserves the native ordinary/routed comparison before callers
// compose descriptor and transfer requirements.
class TransformerPackedOperationInventory {
public:
  TransformerPackedOperationInventory(
      const TransformerVulkanExecutionProfile &profile,
      std::size_t request_slots, std::size_t resource_lanes,
      std::size_t maximum_rows, std::size_t maximum_batch_rows,
      std::size_t finalization_lanes,
      const VulkanExpertBatchCapacity &experts = {});
  std::size_t row_tiles() const noexcept { return row_tiles_; }
  bool ordered_evaluation() const noexcept { return ordered_; }
  std::size_t finalization_operations() const noexcept { return finalization_; }
  // Includes the independently live finalization authority.
  std::size_t ordinary_operations() const noexcept { return ordinary_; }
  std::size_t routed_chunk_operations() const noexcept { return routed_; }
  std::size_t operations() const noexcept { return operations_; }

private:
  std::size_t row_tiles_ = 0;
  bool ordered_ = false;
  std::size_t finalization_ = 0, ordinary_ = 0, routed_ = 0, operations_ = 0;
};

std::size_t transformer_shared_converted_scratch_operations(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, std::size_t maximum_batch_rows,
    std::size_t finalization_lanes, std::size_t packed_operations,
    std::size_t projection_banks);
// Maximum input width among actual converted-input projections. Output demand
// controls whether the LM head belongs to this same source inventory.
std::size_t transformer_converted_input_width(
    const TransformerVulkanExecutionProfile &profile,
    DenseTransformerOutputDemand output_demand);

// Existing native shared-arena slot requirement, with block32 conversion row
// capacity and descriptor-compatible alignment. No storage or grant is made.
std::size_t transformer_wide_converted_input_slot_bytes(
    std::size_t rows, std::size_t input_width);
std::size_t transformer_converted_input_slot_bytes(std::size_t rows,
                                                   std::size_t input_width);

// One model-static shared bank, independent of per-graph conversion buffers.
// The selected operation capacity is supplied by the common inventory above;
// capacity and CPU/GPU realization use this one resolved tensor definition.
class TransformerConvertedInputLayout {
public:
  TransformerConvertedInputLayout(
      const TransformerVulkanExecutionProfile &profile, std::size_t rows,
      std::size_t operations, DenseTransformerOutputDemand output_demand,
      std::size_t ordered_projection_banks = 0,
      bool share_wide_conversion = false,
      bool share_tiled_conversion = false);
  bool serial_tiled_conversion() const noexcept {
    return serial_tiled_conversion_;
  }
  std::size_t operations() const noexcept { return operations_; }
  std::size_t slot_bytes() const noexcept { return slot_bytes_; }
  std::size_t bytes() const noexcept {
    return tensor_ ? tensor_->byte_size : 0;
  }
  void append_device_layout(TensorArenaLayout &arena) const;
  TensorHandle realize(TensorArena &arena) const;
  TensorHandle realize_wide(TensorArena &arena) const;
  std::size_t wide_slot_bytes() const noexcept { return wide_slot_bytes_; }
  std::size_t wide_input_width() const noexcept { return wide_input_width_; }

private:
  std::size_t operations_ = 0, slot_bytes_ = 0;
  std::size_t wide_input_width_ = 0, wide_slot_bytes_ = 0;
  bool serial_tiled_conversion_ = false;
  std::optional<TensorDesc> tensor_, wide_tensor_;
};
} // namespace vulformer
