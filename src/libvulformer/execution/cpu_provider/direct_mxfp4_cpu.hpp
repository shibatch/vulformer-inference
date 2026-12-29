#pragma once

#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "gemm_backend.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace vulformer {

struct DirectMxfp4CpuProjectionRequest;
class PreparedDirectMxfp4CpuProjection;

void decode_direct_mxfp4_cpu_block(std::span<const std::uint8_t> blocks,
                                   std::span<const std::uint8_t> scale,
                                   std::span<float> decoded);

// Private test observation. A null observer is the ordinary production-neutral
// operation; no public caller or readiness path can supply this type.
struct DirectMxfp4CpuDecodeObserver {
  std::atomic<std::size_t> block_decodes{0};
};

struct DirectMxfp4CpuProjectionRequest {
  ModelExecutionTensorBinding input;
  std::size_t input_rows = 0;
  std::size_t input_row_stride = 0;
  std::optional<ModelExecutionTensorBinding> bias;
  ModelExecutionTensorBinding output;
  std::size_t output_row_stride = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
  std::shared_ptr<DirectMxfp4CpuDecodeObserver> observer;
};

class PreparedDirectMxfp4CpuProjection final {
public:
  PreparedDirectMxfp4CpuProjection(const PreparedDirectMxfp4CpuProjection &) =
      delete;
  PreparedDirectMxfp4CpuProjection &
  operator=(const PreparedDirectMxfp4CpuProjection &) = delete;
  PreparedDirectMxfp4CpuProjection(
      PreparedDirectMxfp4CpuProjection &&) noexcept = default;
  PreparedDirectMxfp4CpuProjection &
  operator=(PreparedDirectMxfp4CpuProjection &&) = delete;

  void execute() const noexcept;
  std::size_t n_begin() const noexcept;
  std::size_t n_end() const noexcept;

private:
  friend PreparedDirectMxfp4CpuProjection
  prepare_direct_mxfp4_cpu_projection(Mxfp4WeightBinding,
                                      const DirectMxfp4CpuProjectionRequest &);
  PreparedDirectMxfp4CpuProjection(
      Mxfp4WeightBinding,
      const DirectMxfp4CpuProjectionRequest &) noexcept;
  Mxfp4WeightBinding binding_;
  ModelExecutionTensorBinding input_;
  std::optional<ModelExecutionTensorBinding> bias_;
  ModelExecutionTensorBinding output_;
  std::shared_ptr<DirectMxfp4CpuDecodeObserver> observer_;
  std::size_t input_rows_ = 0;
  std::size_t input_row_stride_ = 0;
  std::size_t output_row_stride_ = 0;
  std::size_t n_begin_ = 0;
  std::size_t n_end_ = 0;
};

PreparedDirectMxfp4CpuProjection prepare_direct_mxfp4_cpu_projection(
    Mxfp4WeightBinding binding,
    const DirectMxfp4CpuProjectionRequest &request);

PreparedGemm prepare_direct_mxfp4_cpu_as_prepared_gemm(
    Mxfp4WeightBinding binding,
    std::shared_ptr<const float> bias = {}, std::size_t bias_elements = 0,
    std::string label = "direct-mxfp4-cpu", bool vnni = false);

} // namespace vulformer
