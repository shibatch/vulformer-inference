#pragma once

#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "representation/four_bit_import/four_bit_import.hpp"
#include "gemm_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace vulformer {

struct FourBitCpuGemmRequest {
  ModelExecutionTensorBinding input;
  std::size_t input_rows = 0;
  std::size_t input_row_stride = 0;
  std::optional<ModelExecutionTensorBinding> bias;
  ModelExecutionTensorBinding output;
  std::size_t output_row_stride = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
};

class PreparedFourBitCpuGemm final {
public:
  PreparedFourBitCpuGemm(const PreparedFourBitCpuGemm &) = delete;
  PreparedFourBitCpuGemm &operator=(const PreparedFourBitCpuGemm &) = delete;
  PreparedFourBitCpuGemm(PreparedFourBitCpuGemm &&) noexcept = default;
  PreparedFourBitCpuGemm &operator=(PreparedFourBitCpuGemm &&) = delete;

  void execute() const;

private:
  friend PreparedFourBitCpuGemm prepare_four_bit_cpu_gemm(
      std::shared_ptr<const four_bit_import::Owner>,
      const FourBitCpuGemmRequest &);
  PreparedFourBitCpuGemm(
      std::shared_ptr<const four_bit_import::Owner> weight,
      const FourBitCpuGemmRequest &request);

  std::shared_ptr<const four_bit_import::Owner> weight_;
  ModelExecutionTensorBinding input_;
  std::optional<ModelExecutionTensorBinding> bias_;
  ModelExecutionTensorBinding output_;
  std::size_t input_rows_ = 0;
  std::size_t input_row_stride_ = 0;
  std::size_t output_row_stride_ = 0;
  std::size_t n_begin_ = 0;
  std::size_t n_end_ = 0;
};

PreparedFourBitCpuGemm prepare_four_bit_cpu_gemm(
    std::shared_ptr<const four_bit_import::Owner> weight,
    const FourBitCpuGemmRequest &request);

// The ordinary transformer projection interface shares the same arithmetic
// owner with the physical-binding API above. The bias remains borrowed, as in
// the existing packed CPU projection owner.
PreparedGemm prepare_four_bit_cpu_as_prepared_gemm(
    std::shared_ptr<const four_bit_import::Owner> weight, const float *bias,
    std::string label, bool bias_after_dot = false);
PreparedGemm prepare_four_bit_cpu_row_slice_as_prepared_gemm(
    std::shared_ptr<const four_bit_import::Owner> weight,
    std::size_t first_row, std::size_t row_count, const float *bias,
    std::string label, bool bias_after_dot = false);

struct FourBitCpuEmbeddingGatherRequest {
  DirectPackedCpuTokenIdBinding token_ids;
  ModelExecutionTensorBinding output;
  std::size_t output_row_stride = 0;
  float decoded_value_scale = 1.0F;
};

class PreparedFourBitCpuEmbeddingGather final {
public:
  PreparedFourBitCpuEmbeddingGather(
      const PreparedFourBitCpuEmbeddingGather &) = delete;
  PreparedFourBitCpuEmbeddingGather &
  operator=(const PreparedFourBitCpuEmbeddingGather &) = delete;
  PreparedFourBitCpuEmbeddingGather(
      PreparedFourBitCpuEmbeddingGather &&) noexcept = default;
  PreparedFourBitCpuEmbeddingGather &
  operator=(PreparedFourBitCpuEmbeddingGather &&) = delete;

  void execute() const;

private:
  friend PreparedFourBitCpuEmbeddingGather prepare_four_bit_cpu_embedding_gather(
      std::shared_ptr<const four_bit_import::Owner>,
      const FourBitCpuEmbeddingGatherRequest &);
  PreparedFourBitCpuEmbeddingGather(
      std::shared_ptr<const four_bit_import::Owner> weight,
      const FourBitCpuEmbeddingGatherRequest &request);

  std::shared_ptr<const four_bit_import::Owner> weight_;
  DirectPackedCpuTokenIdBinding token_ids_;
  ModelExecutionTensorBinding output_;
  std::size_t output_row_stride_ = 0;
  float decoded_value_scale_ = 1.0F;
};

PreparedFourBitCpuEmbeddingGather prepare_four_bit_cpu_embedding_gather(
    std::shared_ptr<const four_bit_import::Owner> weight,
    const FourBitCpuEmbeddingGatherRequest &request);

// The same exact palette gather serves original physical bindings and
// retained GGUF matrix/expert slices. The caller validates output ownership.
void execute_four_bit_cpu_embedding_gather_rows(
    const four_bit_import::Owner &weight, std::size_t first_row,
    std::size_t row_count, std::span<const std::int64_t> tokens,
    const ModelExecutionTensorBinding &output, std::size_t output_row_stride,
    float decoded_value_scale);

} // namespace vulformer
