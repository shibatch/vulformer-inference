#pragma once

#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace vulformer {

// Converts one Float32 value to the canonical binary16 RNE bit pattern.
std::uint16_t cpu_float32_to_float16_rne(float value) noexcept;

// Saturates finite producer values before canonical Float16 RNE storage.
std::uint16_t cpu_float32_to_float16_saturated_rne(float value) noexcept;

// Converts one canonical binary16 bit pattern to Float32.
float cpu_float16_to_float32(std::uint16_t bits) noexcept;

// Converts one Float32 value to the canonical bfloat16 RNE bit pattern.
std::uint16_t cpu_float32_to_bfloat16_rne(float value) noexcept;

// Converts one canonical bfloat16 bit pattern to Float32.
float cpu_bfloat16_to_float32(std::uint16_t bits) noexcept;

// Validates a local host tensor as one exact activation-storage binding.
void validate_cpu_activation_binding(const ModelExecutionTensorBinding &binding,
                                     ModelExecutionTensorBindingRole role,
                                     ActivationStorageMode mode,
                                     std::span<const std::int64_t> shape,
                                     const char *diagnostic);

// Loads one retained activation value and expands it for Float32 arithmetic.
float load_cpu_activation(const ModelExecutionTensorBinding &binding,
                          std::size_t index) noexcept;

// Stores one Float32 arithmetic result using the tensor's canonical RNE form.
void store_cpu_activation(const ModelExecutionTensorBinding &binding,
                          std::size_t index, float value) noexcept;

// Adds two retained values and applies a Float32 scale before one output store.
void store_cpu_activation_scaled_sum(const ModelExecutionTensorBinding &output,
                                     std::size_t output_index,
                                     const ModelExecutionTensorBinding &left,
                                     std::size_t left_index,
                                     const ModelExecutionTensorBinding &right,
                                     std::size_t right_index,
                                     float scale) noexcept;

// Expands a contiguous activation range into caller-owned Float32 scratch.
void load_cpu_activation_range(const ModelExecutionTensorBinding &binding,
                               std::size_t begin,
                               std::span<float> destination) noexcept;

// Narrows caller-owned Float32 arithmetic output into a retained activation.
void store_cpu_activation_range(const ModelExecutionTensorBinding &binding,
                                std::size_t begin,
                                std::span<const float> source) noexcept;

// Copies retained values without an expansion/narrowing boundary. Both ranges
// are validated before mutation; equal dtypes and overlapping views preserve
// the original bits. Bindings retain storage through the synchronous copy.
void copy_cpu_activation_range(const ModelExecutionTensorBinding &source,
                               std::size_t source_begin,
                               const ModelExecutionTensorBinding &destination,
                               std::size_t destination_begin,
                               std::size_t count);

} // namespace vulformer
