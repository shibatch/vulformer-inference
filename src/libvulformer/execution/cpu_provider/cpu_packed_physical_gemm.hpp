#pragma once

#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"

namespace vulformer {

class Mxfp4WeightBinding;

PhysicalGemmWeightFormat
physical_gemm_weight_format(PackedGgufWeightFormat format);

// Representation fields only; model, operation and split policy belong to the
// semantic caller. Retains the exact source owner and byte range.
void bind_cpu_physical_gemm_weight(const TransformerWeightParameter &weight,
                                   PhysicalGemmCompatibilityKey &key);

// MXFP4 has two retained source planes; semantic/split policy remains
// caller-owned.
void bind_cpu_physical_gemm_weight(const Mxfp4WeightBinding &weight,
                                   PhysicalGemmCompatibilityKey &key);

PhysicalStorageRange
cpu_host_physical_range(const ModelExecutionTensorBinding &binding);

} // namespace vulformer
