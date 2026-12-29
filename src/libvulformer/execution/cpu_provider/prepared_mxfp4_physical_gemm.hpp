#pragma once

#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace vulformer {

struct PreparedMxfp4PhysicalGemmRequest {
  Mxfp4WeightBinding weight;
  std::shared_ptr<const float> bias;
  std::size_t bias_elements = 0;
  std::uint64_t bias_storage_identity = 0;
  std::size_t execution_unit = 0;
  PhysicalGemmSemantic semantic = PhysicalGemmSemantic::FfnProjection;
  std::size_t n_split_alignment = 1;
  std::size_t target_n_job_width = 1;
  std::size_t max_n_jobs = 1;
};

struct PreparedMxfp4PhysicalGemm {
  PhysicalGemmCompatibilityKey compatibility;
  std::shared_ptr<const PhysicalGemmBackendBinding> backend;
};

PreparedMxfp4PhysicalGemm prepare_mxfp4_physical_gemm(
    PreparedMxfp4PhysicalGemmRequest request);

} // namespace vulformer
