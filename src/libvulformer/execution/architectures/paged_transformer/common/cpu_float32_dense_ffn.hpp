#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include <cstddef>
#include <memory>
#include <optional>

namespace vulformer {

enum class CpuFloat32DenseFfnActivation { GeluPytorchTanh };

class CpuFloat32DenseFfnConfig {
public:
  CpuFloat32DenseFfnConfig(std::size_t packed_rows, std::size_t hidden_width,
                           std::size_t intermediate_width, float epsilon,
                           CpuFloat32DenseFfnActivation activation);

  std::size_t packed_rows() const noexcept;
  std::size_t hidden_width() const noexcept;
  std::size_t intermediate_width() const noexcept;
  float epsilon() const noexcept;

private:
  std::size_t packed_rows_;
  std::size_t hidden_width_;
  std::size_t intermediate_width_;
  float epsilon_;
  CpuFloat32DenseFfnActivation activation_;
};

struct CpuFloat32DenseFfnParameters {
  ModelExecutionTensorBinding pre_norm_weight;
  TransformerWeightParameter gate_weight;
  std::optional<ModelExecutionTensorBinding> gate_bias;
  TransformerWeightParameter up_weight;
  std::optional<ModelExecutionTensorBinding> up_bias;
  TransformerWeightParameter down_weight;
  std::optional<ModelExecutionTensorBinding> down_bias;
  ModelExecutionTensorBinding post_norm_weight;
  std::optional<ModelExecutionTensorBinding> output_scalar;
};

struct CpuFloat32DenseFfnWorkspace {
  ModelExecutionTensorBinding pre_norm;
  ModelExecutionTensorBinding gate;
  ModelExecutionTensorBinding up;
  ModelExecutionTensorBinding activated_gate;
  ModelExecutionTensorBinding gated_product;
  ModelExecutionTensorBinding down;
  ModelExecutionTensorBinding post_norm;
};

class PreparedCpuFloat32DenseFfn {
public:
  PreparedCpuFloat32DenseFfn(CpuFloat32DenseFfnConfig config,
                             ModelExecutionTensorBinding input,
                             CpuFloat32DenseFfnParameters parameters,
                             CpuFloat32DenseFfnWorkspace workspace,
                             ModelExecutionTensorBinding output);
  ~PreparedCpuFloat32DenseFfn();
  PreparedCpuFloat32DenseFfn(const PreparedCpuFloat32DenseFfn &) = delete;
  PreparedCpuFloat32DenseFfn &
  operator=(const PreparedCpuFloat32DenseFfn &) = delete;
  PreparedCpuFloat32DenseFfn(PreparedCpuFloat32DenseFfn &&) = delete;
  PreparedCpuFloat32DenseFfn &operator=(PreparedCpuFloat32DenseFfn &&) = delete;

  const CpuFloat32DenseFfnConfig &config() const noexcept;
  const ModelExecutionTensorBinding &input() const noexcept;
  const CpuFloat32DenseFfnParameters &parameters() const noexcept;
  const CpuFloat32DenseFfnWorkspace &workspace() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;

private:
  class Impl;
  friend class CpuFloat32DenseFfnExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32DenseFfnExecutor {
public:
  void execute(const PreparedCpuFloat32DenseFfn &prepared) const noexcept;
};

} // namespace vulformer
