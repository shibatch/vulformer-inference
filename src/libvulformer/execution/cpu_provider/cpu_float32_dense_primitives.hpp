#pragma once

#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "model.hpp"
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

// Canonical Float32 SiLU arithmetic shared by FFN products and convolution
// activations. It owns no tensor, allocation or scheduling policy.
float cpu_float32_silu(float value) noexcept;
float cpu_float32_sigmoid(float value) noexcept;
inline float cpu_float32_gelu_pytorch_tanh(float value) noexcept {
  constexpr float sqrt_two_over_pi = 0.7978845608028654f;
  constexpr float cubic_coefficient = 0.044715f;
  return 0.5f * value *
         (1.0f +
          std::tanh(sqrt_two_over_pi *
                    (value + cubic_coefficient * value * value * value)));
}

// Projected multimodal rows are already in the model's embedding space.
struct CpuProjectedEmbeddingRows {
  std::size_t first_row;
  ModelExecutionTensorBinding rows;
};

class PreparedCpuFloat32EmbeddingLookup {
public:
  PreparedCpuFloat32EmbeddingLookup(std::vector<std::int64_t> token_ids,
                                    TransformerWeightParameter embedding,
                                    ModelExecutionTensorBinding output,
                                    float decoded_value_scale = 1.0F,
                                    std::vector<CpuProjectedEmbeddingRows>
                                        projected_rows = {});
  const ModelExecutionTensorBinding &output() const noexcept;

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  std::vector<std::int64_t> token_ids_;
  TransformerWeightParameter embedding_;
  ModelExecutionTensorBinding output_;
  // Selected packed gathers retain the consumed token vector through a
  // read-only storage view; other representations allocate no packed work.
  std::shared_ptr<const PreparedDirectPackedCpuEmbeddingGather>
      packed_embedding_;
  std::size_t vocabulary_size_, hidden_width_;
  std::vector<CpuProjectedEmbeddingRows> projected_rows_;
  float decoded_value_scale_ = 1.0F;
};

class PreparedCpuFloat32RmsNorm {
public:
  enum class HeadWeights { Shared, PerHead };
  PreparedCpuFloat32RmsNorm(ModelExecutionTensorBinding input,
                            ModelExecutionTensorBinding weight,
                            ModelExecutionTensorBinding output, float epsilon,
                            RmsNormWeightKind weight_kind);
  // Scaleless normalization shares the reduction and performs no weight read
  // or ones allocation. Exact in-place activation views remain supported.
  PreparedCpuFloat32RmsNorm(ModelExecutionTensorBinding input,
                            ModelExecutionTensorBinding output, float epsilon);
  // Treat each retained activation row as consecutive heads. Preparation
  // changes only the logical views; the existing reduction/store owns the
  // arithmetic and execution remains allocation-free.
  PreparedCpuFloat32RmsNorm(
      ModelExecutionTensorBinding input, ModelExecutionTensorBinding weight,
      ModelExecutionTensorBinding output, float epsilon, std::size_t head_count,
      RmsNormWeightKind weight_kind = RmsNormWeightKind::Direct,
      HeadWeights head_weights = HeadWeights::Shared);
  PreparedCpuFloat32RmsNorm(const PreparedCpuFloat32RmsNorm &) = default;
  PreparedCpuFloat32RmsNorm &
  operator=(const PreparedCpuFloat32RmsNorm &) = delete;
  PreparedCpuFloat32RmsNorm(PreparedCpuFloat32RmsNorm &&) = delete;
  PreparedCpuFloat32RmsNorm &operator=(PreparedCpuFloat32RmsNorm &&) = delete;

  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  PreparedCpuFloat32RmsNorm(ModelExecutionTensorBinding input,
                            std::optional<ModelExecutionTensorBinding> weight,
                            ModelExecutionTensorBinding output, float epsilon,
                            RmsNormWeightKind weight_kind,
                            std::size_t weight_groups = 1);
  ModelExecutionTensorBinding input_;
  std::optional<ModelExecutionTensorBinding> weight_;
  ModelExecutionTensorBinding output_;
  std::size_t packed_rows_;
  std::size_t width_;
  std::size_t weight_groups_;
  float epsilon_;
  RmsNormWeightKind weight_kind_;
};

class PreparedCpuFloat32LinearProjection {
public:
  PreparedCpuFloat32LinearProjection(
      ModelExecutionTensorBinding input, TransformerWeightParameter weight,
      std::optional<ModelExecutionTensorBinding> bias,
      ModelExecutionTensorBinding output);
  PreparedCpuFloat32LinearProjection(
      const PreparedCpuFloat32LinearProjection &) = default;
  PreparedCpuFloat32LinearProjection &
  operator=(const PreparedCpuFloat32LinearProjection &) = delete;
  PreparedCpuFloat32LinearProjection(PreparedCpuFloat32LinearProjection &&) =
      delete;
  PreparedCpuFloat32LinearProjection &
  operator=(PreparedCpuFloat32LinearProjection &&) = delete;

  const ModelExecutionTensorBinding &output() const noexcept;

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  ModelExecutionTensorBinding input_;
  TransformerWeightParameter weight_;
  std::optional<PreparedGemm> retained_weight_gemm_;
  std::optional<ModelExecutionTensorBinding> bias_;
  ModelExecutionTensorBinding output_;
  std::size_t packed_rows_;
  std::size_t input_width_;
  std::size_t output_width_;
};

class PreparedCpuFloat32ResidualAdd {
public:
  PreparedCpuFloat32ResidualAdd(ModelExecutionTensorBinding lhs,
                                ModelExecutionTensorBinding rhs,
                                ModelExecutionTensorBinding output);
  PreparedCpuFloat32ResidualAdd(const PreparedCpuFloat32ResidualAdd &) =
      default;
  PreparedCpuFloat32ResidualAdd &
  operator=(const PreparedCpuFloat32ResidualAdd &) = delete;
  PreparedCpuFloat32ResidualAdd(PreparedCpuFloat32ResidualAdd &&) = delete;
  PreparedCpuFloat32ResidualAdd &
  operator=(PreparedCpuFloat32ResidualAdd &&) = delete;

  const ModelExecutionTensorBinding &output() const noexcept;

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  ModelExecutionTensorBinding lhs_;
  ModelExecutionTensorBinding rhs_;
  ModelExecutionTensorBinding output_;
  std::size_t packed_rows_;
  std::size_t width_;
};

// Applies one sigmoid gate to each complete row. Bindings retain the input,
// scalar gates and output; preparation owns shape/alias validation. Execution
// needs no scratch and may replace the input exactly, never the broadcast gate.
class PreparedCpuFloat32RowSigmoidMultiply {
public:
  PreparedCpuFloat32RowSigmoidMultiply(ModelExecutionTensorBinding input,
                                       ModelExecutionTensorBinding gates,
                                       ModelExecutionTensorBinding output);

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  ModelExecutionTensorBinding input_, gates_, output_;
  std::size_t rows_, width_;
};

// Row normalization shares the same reduction for affine and parameter-free
// forms. Omitting affine weights avoids allocating synthetic ones and zeros.
class PreparedCpuFloat32LayerNorm {
public:
  PreparedCpuFloat32LayerNorm(ModelExecutionTensorBinding input,
                              ModelExecutionTensorBinding weight,
                              ModelExecutionTensorBinding bias,
                              ModelExecutionTensorBinding output,
                              float epsilon);
  PreparedCpuFloat32LayerNorm(ModelExecutionTensorBinding input,
                              ModelExecutionTensorBinding output,
                              float epsilon);

private:
  PreparedCpuFloat32LayerNorm(ModelExecutionTensorBinding input,
                              std::optional<ModelExecutionTensorBinding> weight,
                              std::optional<ModelExecutionTensorBinding> bias,
                              ModelExecutionTensorBinding output,
                              float epsilon);

  friend class CpuFloat32DensePrimitiveExecutor;
  ModelExecutionTensorBinding input_, output_;
  std::optional<ModelExecutionTensorBinding> weight_, bias_;
  std::size_t rows_, width_;
  float epsilon_;
};

// Noncausal attention over projected token-major Q, K and V. K and V may
// have a different row count from Q. An additive score bias is copied once
// and shared by all queries and heads. Scratch belongs to this invocation.
class PreparedCpuFloat32BidirectionalAttention {
public:
  PreparedCpuFloat32BidirectionalAttention(
      ModelExecutionTensorBinding query, ModelExecutionTensorBinding key,
      ModelExecutionTensorBinding value, ModelExecutionTensorBinding output,
      std::size_t heads, std::span<const float> key_bias = {},
      std::optional<float> scale = std::nullopt,
      std::optional<std::size_t> kv_heads = std::nullopt);

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  ModelExecutionTensorBinding query_, key_, value_, output_;
  std::size_t query_rows_, key_rows_, width_, kv_width_, head_width_, kv_group_;
  float scale_;
  std::vector<float> key_bias_;
  mutable std::vector<float> scores_;
};

// Computes the source-declared clipped SwiGLU on interleaved gate/up rows.
// The optional activated-gate trace needs no bank when absent; the product is
// required. Callers own all storage, with no routing policy in this operation.
void apply_cpu_float32_clipped_swiglu(std::span<const float> gate_up,
                                      std::size_t selected_rows,
                                      std::size_t intermediate_width,
                                      float gate_alpha, float gate_limit,
                                      std::span<float> activated_gate,
                                      std::span<float> gated_product) noexcept;

enum class CpuGatedActivationKind { Silu, GeluPytorchTanh, ClippedSwiGlu, Sigmoid };

// Expands gate/up values, computes the selected gate activation times up in
// Float32 and stores the final product once for all dense FFN families.
class PreparedCpuFloat32GatedMultiply {
public:
  PreparedCpuFloat32GatedMultiply(
      ModelExecutionTensorBinding gate, ModelExecutionTensorBinding up,
      ModelExecutionTensorBinding output,
      CpuGatedActivationKind activation = CpuGatedActivationKind::Silu,
      float alpha = 1.702f, float limit = 7.0f);

private:
  friend class CpuFloat32DensePrimitiveExecutor;
  ModelExecutionTensorBinding gate_, up_, output_;
  std::size_t elements_;
  CpuGatedActivationKind activation_;
  float alpha_, limit_;
};

class CpuFloat32DensePrimitiveExecutor {
public:
  void execute(const PreparedCpuFloat32EmbeddingLookup &) const noexcept;
  void execute(const PreparedCpuFloat32RmsNorm &prepared) const noexcept;
  void
  execute(const PreparedCpuFloat32LinearProjection &prepared) const noexcept;
  void execute(const PreparedCpuFloat32ResidualAdd &prepared) const noexcept;
  void
  execute(const PreparedCpuFloat32RowSigmoidMultiply &prepared) const noexcept;
  void execute(const PreparedCpuFloat32GatedMultiply &prepared) const noexcept;
  void execute(const PreparedCpuFloat32LayerNorm &prepared) const noexcept;
  void execute(
      const PreparedCpuFloat32BidirectionalAttention &prepared) const noexcept;

private:
  void gather_token_embeddings(
      const PreparedCpuFloat32EmbeddingLookup &) const noexcept;
};

} // namespace vulformer
