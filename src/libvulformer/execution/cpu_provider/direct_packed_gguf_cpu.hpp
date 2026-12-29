#pragma once

#include "execution/model_instance/packed_gguf_weight_binding.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "gemm_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace vulformer {

enum class Q3CpuTensorPlacement {
  PackedGemm,
  PackedEmbeddingGather,
  ExistingFloat32Operation,
};

Q3CpuTensorPlacement q3_1_cpu_tensor_placement(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor);

ModelExecutionTensorBinding bind_q3_1_retained_float32_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor);

// Materializes one retained F32 or BF16 GGUF parameter as the Float32 tensor
// consumed by non-weight operations while retaining exact package semantics.
ModelExecutionTensorBinding bind_retained_gguf_float32_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor);

// Materializes a CPU matrix cache without changing the retained packed
// source used by other providers. Called only during package preparation.
ModelExecutionTensorBinding
materialize_direct_packed_cpu_weight(const PackedGgufWeightBinding &weight);

// Copies exactly one logical matrix row through the canonical block decoder.
// Cold compositions can retain only their selected derived planes rather than
// first allocating a complete decoded matrix.
void copy_direct_packed_cpu_weight_row(const PackedGgufWeightBinding &weight,
                                       std::size_t row,
                                       std::span<float> output);

// Copies a contiguous logical column window using the same bounded decoder.
// The original physical row padding and source authority stay unchanged.
void copy_direct_packed_cpu_weight_columns(
    const PackedGgufWeightBinding &weight, std::size_t row,
    std::size_t column_begin, std::span<float> output);

// Produces an owned mutable F32 cache for a CPU composition that cannot use
// a read-only mapped parameter directly, preserving the original source.
ModelExecutionTensorBinding materialize_gguf_float32_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor);

void decode_direct_packed_cpu_block(PackedGgufWeightFormat format,
                                    std::span<const std::uint8_t> block,
                                    std::span<float> decoded);

// Canonical block-32 integer code expansion, shared by floating and VNNI
// consumers. Q5_1 also supplies its independent affine minimum.
float decode_direct_packed_cpu_q4_0_codes(
    std::span<const std::uint8_t, 18> block,
    std::span<std::int16_t, 32> codes) noexcept;
float decode_direct_packed_cpu_q5_0_codes(
    std::span<const std::uint8_t, 22> block,
    std::span<std::int16_t, 32> codes) noexcept;
std::pair<float, float> decode_direct_packed_cpu_q5_1_codes(
    std::span<const std::uint8_t, 24> block,
    std::span<std::int16_t, 32> codes) noexcept;
float decode_direct_packed_cpu_q8_0_codes(
    std::span<const std::uint8_t, 34> block,
    std::span<std::int16_t, 32> codes) noexcept;
// Signed K-format subblocks retain their two independent 16-value scales.
// The returned pair is already multiplied by the superblock's F16 factor.
std::pair<float, float> decode_direct_packed_cpu_q3_k_subblock(
    std::span<const std::uint8_t, 110> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept;
std::pair<float, float> decode_direct_packed_cpu_q6_k_subblock(
    std::span<const std::uint8_t, 210> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept;
// Affine K-format return values are the already-scaled code multiplier and
// the amount subtracted from each weight in the selected 32-value subblock.
std::pair<float, float> decode_direct_packed_cpu_q4_k_subblock(
    std::span<const std::uint8_t, 144> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept;
std::pair<float, float> decode_direct_packed_cpu_q5_k_subblock(
    std::span<const std::uint8_t, 176> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept;
// IQ4_NL and IQ4_XS share the nonlinear signed codebook. XS returns its
// independent six-bit signed subblock scale separately from the F16 delta.
float decode_direct_packed_cpu_iq4_nl_codes(
    std::span<const std::uint8_t, 18> block,
    std::span<std::int16_t, 32> codes) noexcept;
std::pair<float, int> decode_direct_packed_cpu_iq4_xs_subblock(
    std::span<const std::uint8_t, 136> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept;

// Internal VNNI candidate. Ordinary selection is limited to formats whose
// numerical and matched-cost evidence qualifies them.
// M8 N tiles 1..12 select fully unrolled named-accumulator specializations;
// other M shapes and residual columns keep the common generic kernel.
PreparedGemm
prepare_direct_packed_cpu_vnni_gemm(PackedGgufWeightBinding binding,
                                    const float *bias, std::string label,
                                    ComputationMode mode,
                                    std::size_t m8_n_tile = 8);

struct DirectPackedCpuGemmRequest {
  ModelExecutionTensorBinding input;
  std::size_t input_rows = 0;
  std::size_t input_row_stride = 0;
  std::optional<ModelExecutionTensorBinding> bias;
  ModelExecutionTensorBinding output;
  std::size_t output_row_stride = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
};

class PreparedDirectPackedCpuGemm final {
public:
  PreparedDirectPackedCpuGemm(const PreparedDirectPackedCpuGemm &) = delete;
  PreparedDirectPackedCpuGemm &
  operator=(const PreparedDirectPackedCpuGemm &) = delete;
  PreparedDirectPackedCpuGemm(PreparedDirectPackedCpuGemm &&) noexcept =
      default;
  PreparedDirectPackedCpuGemm &
  operator=(PreparedDirectPackedCpuGemm &&) noexcept = delete;

  void execute() const noexcept;
  std::size_t n_begin() const noexcept;
  std::size_t n_end() const noexcept;

private:
  friend PreparedDirectPackedCpuGemm
  prepare_direct_packed_cpu_gemm(PackedGgufWeightBinding,
                                 const DirectPackedCpuGemmRequest &);
  PreparedDirectPackedCpuGemm(PackedGgufWeightBinding,
                              const DirectPackedCpuGemmRequest &) noexcept;
  PackedGgufWeightBinding binding_;
  ModelExecutionTensorBinding input_;
  std::optional<ModelExecutionTensorBinding> bias_;
  ModelExecutionTensorBinding output_;
  std::size_t input_rows_ = 0;
  std::size_t input_row_stride_ = 0;
  std::size_t output_row_stride_ = 0;
  std::size_t n_begin_ = 0;
  std::size_t n_end_ = 0;
};

PreparedDirectPackedCpuGemm
prepare_direct_packed_cpu_gemm(PackedGgufWeightBinding binding,
                               const DirectPackedCpuGemmRequest &request);

PreparedGemm
prepare_direct_packed_cpu_as_prepared_gemm(PackedGgufWeightBinding binding,
                                           std::string label);

// Prepares the same packed GEMM while borrowing caller-retained Float32 bias.
PreparedGemm
prepare_direct_packed_cpu_as_prepared_gemm(PackedGgufWeightBinding binding,
                                           const float *bias, std::string label,
                                           bool bias_after_dot = false);

class DirectPackedCpuTokenIdBinding final {
public:
  DirectPackedCpuTokenIdBinding(std::shared_ptr<TensorStorage> storage,
                                std::size_t offset_bytes,
                                std::size_t token_count);
  const std::shared_ptr<TensorStorage> &storage() const noexcept;
  std::size_t offset_bytes() const noexcept;
  std::size_t token_count() const noexcept;

private:
  std::shared_ptr<TensorStorage> storage_;
  std::size_t offset_bytes_ = 0;
  std::size_t token_count_ = 0;
};

struct DirectPackedCpuEmbeddingGatherRequest {
  DirectPackedCpuTokenIdBinding token_ids;
  ModelExecutionTensorBinding output;
  std::size_t output_row_stride = 0;
  // Applies architecture-owned scalar policy to each decoded Float32 value
  // before the gather performs its sole activation-storage narrowing.
  float decoded_value_scale = 1.0F;
};

class PreparedDirectPackedCpuEmbeddingGather final {
public:
  PreparedDirectPackedCpuEmbeddingGather(
      const PreparedDirectPackedCpuEmbeddingGather &) = delete;
  PreparedDirectPackedCpuEmbeddingGather &
  operator=(const PreparedDirectPackedCpuEmbeddingGather &) = delete;
  PreparedDirectPackedCpuEmbeddingGather(
      PreparedDirectPackedCpuEmbeddingGather &&) noexcept = default;
  PreparedDirectPackedCpuEmbeddingGather &
  operator=(PreparedDirectPackedCpuEmbeddingGather &&) noexcept = delete;

  void execute() const noexcept;

private:
  friend PreparedDirectPackedCpuEmbeddingGather
  prepare_direct_packed_cpu_embedding_gather(
      PackedGgufWeightBinding, const DirectPackedCpuEmbeddingGatherRequest &);
  PreparedDirectPackedCpuEmbeddingGather(
      PackedGgufWeightBinding,
      const DirectPackedCpuEmbeddingGatherRequest &) noexcept;
  PackedGgufWeightBinding binding_;
  DirectPackedCpuTokenIdBinding token_ids_;
  ModelExecutionTensorBinding output_;
  std::size_t output_row_stride_ = 0;
  float decoded_value_scale_ = 1.0F;
};

PreparedDirectPackedCpuEmbeddingGather
prepare_direct_packed_cpu_embedding_gather(
    PackedGgufWeightBinding binding,
    const DirectPackedCpuEmbeddingGatherRequest &request);

} // namespace vulformer
