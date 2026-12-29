#pragma once

#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vulformer {

struct CpuFloat32RoutedExpertsConfig {
  int rows, hidden_width, expert_count, top_k, intermediate_width;
  float gate_alpha, gate_limit;
};

struct CpuFloat32RoutedExpertsParameters {
  ModelExecutionTensorBinding router_weight, router_bias, gate_up_weight,
      gate_up_bias, down_weight, down_bias;
};

class CpuInt32Workspace {
public:
  class Storage {
  public:
    explicit Storage(std::size_t count);
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;
    Storage(Storage &&) = delete;
    Storage &operator=(Storage &&) = delete;
    std::size_t size() const noexcept;

  private:
    std::unique_ptr<std::int32_t[]> values_;
    std::size_t count_;
    friend class CpuInt32Workspace;
  };

  CpuInt32Workspace(std::shared_ptr<Storage> storage,
                    std::size_t offset, std::size_t count);
  std::span<std::int32_t> values() const noexcept;

private:
  std::shared_ptr<Storage> storage_;
  std::size_t offset_, count_;
};

struct CpuFloat32RoutedExpertsWorkspace {
  ModelExecutionTensorBinding router_logits;
  CpuInt32Workspace selected_logical_experts;
  ModelExecutionTensorBinding selected_weights, gate_up, activated_gate,
      gated_product, expert_output, weighted_output;
};


void merge_cpu_float32_routed_expert_outputs(
    std::span<const std::int32_t> selected_logical_experts,
    std::span<const float> selected_weights, std::size_t rows,
    std::size_t expert_count, std::size_t top_k, std::size_t hidden_width,
    std::span<const float> expert_output, std::span<float> weighted_output,
    std::span<float> merged_output) noexcept;

class PreparedCpuFloat32RoutedExperts {
public:
  PreparedCpuFloat32RoutedExperts(
      CpuFloat32RoutedExpertsConfig config,
      ModelExecutionTensorBinding input,
      CpuFloat32RoutedExpertsParameters parameters,
      std::span<const int> logical_to_physical,
      CpuFloat32RoutedExpertsWorkspace workspace,
      ModelExecutionTensorBinding output,
      bool packed_expert_weights = false);
  ~PreparedCpuFloat32RoutedExperts();
  PreparedCpuFloat32RoutedExperts(const PreparedCpuFloat32RoutedExperts &) =
      delete;
  PreparedCpuFloat32RoutedExperts &
  operator=(const PreparedCpuFloat32RoutedExperts &) = delete;
  const CpuFloat32RoutedExpertsConfig &config() const noexcept;
  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  const CpuFloat32RoutedExpertsParameters &parameters() const noexcept;
  const CpuFloat32RoutedExpertsWorkspace &workspace() const noexcept;
  std::span<const int> logical_to_physical() const noexcept;
  void select_prepared_routes() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
  friend class CpuFloat32RoutedExpertsExecutor;
};

class CpuFloat32RoutedExpertsExecutor {
public:
  void execute(const PreparedCpuFloat32RoutedExperts &) const noexcept;
};

} // namespace vulformer
