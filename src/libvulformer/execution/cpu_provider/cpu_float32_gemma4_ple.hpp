#pragma once

#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <memory>

namespace vulformer {

// Explicit PLE/scalar policy binds the shared CPU arithmetic; there is no
// package, service, KV, or Vulkan dependency in this physical primitive.
struct CpuFloat32Gemma4PleParameters {
  ModelExecutionTensorBinding gate_weight;
  ModelExecutionTensorBinding projection_weight;
  ModelExecutionTensorBinding post_norm_weight;
  ModelExecutionTensorBinding layer_scalar;
};

struct CpuFloat32Gemma4PleWorkspace {
  ModelExecutionTensorBinding gate;
  ModelExecutionTensorBinding activated_gate;
  ModelExecutionTensorBinding gated_input;
  ModelExecutionTensorBinding projected;
  ModelExecutionTensorBinding post_norm;
  ModelExecutionTensorBinding residual_sum;
};

class PreparedCpuFloat32Gemma4Ple {
public:
  PreparedCpuFloat32Gemma4Ple(std::size_t packed_rows, std::size_t hidden_width,
                              std::size_t ple_width, float epsilon,
                              ModelExecutionTensorBinding hidden_input,
                              ModelExecutionTensorBinding ple_input,
                              CpuFloat32Gemma4PleParameters parameters,
                              CpuFloat32Gemma4PleWorkspace workspace,
                              ModelExecutionTensorBinding output);
  PreparedCpuFloat32Gemma4Ple(std::size_t packed_rows, std::size_t hidden_width,
                              std::size_t ple_width, float epsilon,
                              ModelExecutionTensorBinding hidden_input,
                              ModelExecutionTensorBinding ple_parent,
                              std::size_t layer_index, std::size_t layer_count,
                              std::size_t row_stride_bytes,
                              std::size_t row_width_bytes,
                              CpuFloat32Gemma4PleParameters parameters,
                              CpuFloat32Gemma4PleWorkspace workspace,
                              ModelExecutionTensorBinding output);
  ~PreparedCpuFloat32Gemma4Ple();
  PreparedCpuFloat32Gemma4Ple(const PreparedCpuFloat32Gemma4Ple &) = delete;
  PreparedCpuFloat32Gemma4Ple &
  operator=(const PreparedCpuFloat32Gemma4Ple &) = delete;
  PreparedCpuFloat32Gemma4Ple(PreparedCpuFloat32Gemma4Ple &&) = delete;
  PreparedCpuFloat32Gemma4Ple &
  operator=(PreparedCpuFloat32Gemma4Ple &&) = delete;

  const ModelExecutionTensorBinding &hidden_input() const noexcept;
  const ModelExecutionTensorBinding &ple_input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  std::size_t packed_rows() const noexcept;
  std::size_t hidden_width() const noexcept;
  std::size_t ple_width() const noexcept;
  std::size_t ple_layer_index() const noexcept;
  std::size_t ple_layer_count() const noexcept;
  std::size_t ple_row_stride_bytes() const noexcept;
  std::size_t ple_row_width_bytes() const noexcept;
  float epsilon() const noexcept;
  const CpuFloat32Gemma4PleParameters &parameters() const noexcept;
  const CpuFloat32Gemma4PleWorkspace &workspace() const noexcept;

private:
  class Impl;
  friend class CpuFloat32Gemma4PleExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32Gemma4PleExecutor {
public:
  void execute(const PreparedCpuFloat32Gemma4Ple &prepared) const noexcept;
};

} // namespace vulformer
