#pragma once

#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <span>

namespace vulformer {

// Resolved contiguous head geometry. Rotated coordinate count and split-half
// partner distance are independent source facts, with no owned workspace.
struct CpuRotaryGeometry {
  std::size_t rows;
  std::size_t heads;
  std::size_t head_width;
  std::size_t rotary_width;
  std::size_t first_position = 0;
  // Zero selects the rotated prefix. Proportional partial RoPE instead pairs
  // across the full source head, leaving a gap in each half untouched.
  std::size_t split_half_pair_span = 0;
};

// Arithmetic over an already validated projection layout. Explicit positions
// override the consecutive first_position + row policy. Pair layout and
// frequency/magnitude are source semantics, independent of storage dtype.
void execute_cpu_rotary(std::span<const float> input, std::span<float> output,
                        const CpuRotaryGeometry &geometry,
                        std::span<const float> frequencies, float magnitude,
                        bool split_half, std::span<const int> positions = {});
void execute_cpu_rotary(const ModelExecutionTensorBinding &input,
                        const ModelExecutionTensorBinding &output,
                        const CpuRotaryGeometry &geometry,
                        std::span<const float> frequencies, float magnitude,
                        bool split_half, std::span<const int> positions = {});

// The ordinary F32 power source uses pow(theta,
// -float(2*pair)/float(head_width)). It shares the resolved-source rotation
// without allocating a frequency table. The source divisor is applied to
// that frequency before multiplication by position, preserving source order.
void execute_cpu_power_rotary(std::span<const float> input,
                              std::span<float> output,
                              const CpuRotaryGeometry &geometry, float theta,
                              float magnitude, bool split_half,
                              std::span<const int> positions = {},
                              float frequency_divisor = 1.0f);
void execute_cpu_power_rotary(const ModelExecutionTensorBinding &input,
                              const ModelExecutionTensorBinding &output,
                              const CpuRotaryGeometry &geometry, float theta,
                              float magnitude, bool split_half,
                              std::span<const int> positions = {},
                              float frequency_divisor = 1.0f);

} // namespace vulformer
