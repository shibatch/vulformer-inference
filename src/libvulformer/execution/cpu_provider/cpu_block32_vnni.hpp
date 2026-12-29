#pragma once

#include "execution/model_instance/packed_gguf_weight_binding.hpp"
#include "gemm_backend.hpp"

namespace vulformer {
class Mxfp4WeightBinding;
// A nonzero row_tile selects a multi-row tile for direct diagnostics; zero
// keeps normal shape selection and the existing Q5_0 M8 specialization.
void execute_cpu_block32_vnni(const PackedGgufWeightBinding &weight,
                              const PreparedGemmNRangeExecutionRequest &request,
                              const float *bias, std::size_t m8_n_tile,
                              std::size_t row_tile = 0);
void execute_cpu_mxfp4_block32_vnni(
    const Mxfp4WeightBinding &weight,
    const PreparedGemmNRangeExecutionRequest &request, const float *bias);
} // namespace vulformer
