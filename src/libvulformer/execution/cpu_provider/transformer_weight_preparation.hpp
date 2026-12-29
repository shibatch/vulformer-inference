#pragma once

#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "gemm_backend.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>

namespace vulformer {

class Mxfp4WeightBinding;

struct PhysicalStorageRange;

// The selected candidate shares one physical converted-input owner across N
// jobs. Correctness and unqualified formats retain floating input.
enum class CpuPackedGemmInputPolicy {
  FloatingOnly,
  DiagnosticBlock32Vnni,
  AutomaticQualified
};
struct CpuTransformerGemmPolicy {
  ComputationMode mode = ComputationMode::Performance;
  CpuPackedGemmInputPolicy input = CpuPackedGemmInputPolicy::FloatingOnly;
  // Ordinary source rounding, independent of the optional VNNI experiment.
  bool float32_bias_initial_accumulator = false;
  bool retained_bias_after_dot = false;
};

inline CpuTransformerGemmPolicy
ordinary_cpu_transformer_gemm_policy(ComputationMode mode) noexcept {
  return {mode, CpuPackedGemmInputPolicy::AutomaticQualified};
}

// Planning and preparation share the same actual format/mode/ISA decision.
bool cpu_transformer_gemm_uses_block32_int16(
    const TransformerWeightParameter &weight,
    CpuTransformerGemmPolicy policy) noexcept;
bool cpu_mxfp4_gemm_uses_block32_int16(
    const Mxfp4WeightBinding &weight,
    CpuTransformerGemmPolicy policy) noexcept;

// CPU dispatch preserves the retained representation and existing arithmetic.
// The prepared operation retains encoded/BF16 source owners; Float32 source
// and optional bias remain borrowed from the caller through physical
// settlement.
PreparedGemm
prepare_transformer_cpu_gemm(const TransformerWeightParameter &weight,
                             std::string label = {});
PreparedGemm prepare_transformer_cpu_gemm(
    const TransformerWeightParameter &weight,
    const std::optional<ModelExecutionTensorBinding> &bias,
    std::string label = {}, CpuTransformerGemmPolicy policy = {});

// Encoded MXFP4 uses the same physical projection consumer. Its existing
// prepared decoder retains both source and optional bias through settlement.
PreparedGemm prepare_transformer_cpu_gemm(
    const Mxfp4WeightBinding &weight,
    const std::optional<ModelExecutionTensorBinding> &bias,
    std::string label = {}, CpuTransformerGemmPolicy policy = {});

// CPU physical compatibility retains the same BF16 source owner and byte span.
PhysicalStorageRange cpu_transformer_bf16_physical_range(
    const TransformerBf16WeightBinding &binding);

// Copies one exact logical row without changing its retained representation.
// Scalar access and packed decoding stay with their existing CPU owners.
void copy_transformer_cpu_weight_row(const TransformerWeightParameter &weight,
                                     std::size_t row, std::span<float> output);

// Selects columns without creating a decoded matrix or changing source layout.
void copy_transformer_cpu_weight_columns(
    const TransformerWeightParameter &weight, std::size_t row,
    std::size_t column_begin, std::span<float> output);

} // namespace vulformer
