#pragma once

#include "core/checked/checked.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/vulkan_provider/quantized_vulkan_physical_layout.hpp"
#include "tensor_arena.hpp"
#include "transformer_execution_description.hpp"
#include "transformer_shared_core_bank_pool.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace vulformer {

// One complete-M bank's transient packed input/output and optional PLE/F32
// pairs. Planning and CPU/GPU realization use the same ordered inventory.
// Global converted-input slots have a different lifetime and stay with their
// operation-capacity owner; acquiring a core does not create another copy.
class TransformerSharedCoreBankLayout {
public:
  struct Initial {
    TensorHandle input;
    TensorHandle output;
    TensorHandle ple_input;
    TensorHandle ple_output;
    TensorHandle float32_input;
    TensorHandle float32_output;

    TransformerSharedCoreBankPool::Resources resources() const {
      return {input, output, ple_input, ple_output, float32_input, float32_output};
    }
  };

  // Covers the widest layer operand. The final projection has its own bank.
  static std::size_t packing_width(const TransformerExecutionConfig &config) {
    return std::max(
        {config.residual_width(), config.intermediate_width,
         config.widest_dense_feed_forward(),
         config.ple_width,
         config.widest_attention_projection(), config.widest_kv_projection()});
  }

  TransformerSharedCoreBankLayout(const TransformerExecutionConfig &config,
                                  std::size_t rows,
                                  std::size_t selector_members)
      : ple_(config.ple_enabled),
        reduced_(config.activation_storage != ActivationStorageMode::Float32) {
    constexpr auto message = "M19.5 shared workspace bytes overflow";
    const auto extent = [&](std::size_t count) {
      const auto narrow = checked::try_narrow<std::int64_t>(count);
      if (!narrow)
        throw std::overflow_error(message);
      return narrow.value();
    };
    const auto activation = [&](std::size_t count) {
      return TensorDesc(activation_tensor_dtype(config.activation_storage),
                        {extent(count)});
    };
    const auto packed_elements = checked_multiply(
        rows, packing_width(config), message);
    initial_.push_back({activation(packed_elements), "packed-input"});
    initial_.push_back({activation(packed_elements), "packed-output"});
    if (ple_) {
      const auto ple_elements =
          checked_multiply(selector_members, config.ple_width, message);
      initial_.push_back(
          {activation(ple_elements), "ple-conditioning-batch-input"});
      initial_.push_back(
          {activation(ple_elements), "ple-conditioning-batch-output"});
    }
    if (reduced_) {
      initial_.push_back(
          {TensorDesc::f32({extent(packed_elements)}), "packed-float32-input"});
      initial_.push_back({TensorDesc::f32({extent(packed_elements)}),
                          "packed-float32-output"});
    }
  }

  void append_device_layout(TensorArenaLayout &layout) const {
    for (const auto &resource : initial_)
      layout.append(resource.desc, kQuantizedVulkanResidentArenaAlignment);
  }
  Initial realize(TensorArena &arena) const {
    Initial result;
    std::size_t index = 0;
    const auto next = [&] {
      const auto &resource = initial_.at(index++);
      return arena.allocate(resource.desc,
                            kQuantizedVulkanResidentArenaAlignment,
                            resource.label);
    };
    result.input = next();
    result.output = next();
    if (ple_) {
      result.ple_input = next();
      result.ple_output = next();
    }
    if (reduced_) {
      result.float32_input = next();
      result.float32_output = next();
    }
    if (index != initial_.size())
      throw std::logic_error("shared workspace core inventory differs");
    return result;
  }

private:
  static std::size_t checked_multiply(std::size_t left, std::size_t right,
                                      const char *message) {
    const auto result = checked::try_multiply(left, right);
    if (!result)
      throw std::overflow_error(message);
    return result.value();
  }
  struct Resource {
    TensorDesc desc;
    const char *label;
  };
  std::vector<Resource> initial_;
  bool ple_;
  bool reduced_;
};

} // namespace vulformer
