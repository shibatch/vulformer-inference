#pragma once

#include "execution/architectures/deepseek/deepseek_mla_state.hpp"
#include "execution/architectures/deepseek/deepseek_v3_model_package.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vulformer {

enum class OperationKind;
class OperationDriver;

struct DeepSeekV3MlaErrorPolicy {
  [[noreturn]] static void invalid(const std::string &diagnostic) {
    throw DeepSeekV3Invalid("DeepSeek V3 " + diagnostic);
  }
};

using DeepSeekV3MlaState = BasicDeepSeekMlaState<DeepSeekV3MlaErrorPolicy>;
using DeepSeekV3MlaStateGeometry = DeepSeekMlaStateGeometry;

struct DeepSeekV3ExecutionRequirements {
  std::size_t state_float_capacity = 0;
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
};

struct DeepSeekV3ExecutionLimits {
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
};

DeepSeekV3ExecutionRequirements
plan_r10_2a_deepseek_v3_execution(const DeepSeekV3ResolvedConfig &config,
                                  std::size_t rows, std::size_t prefix_tokens,
                                  std::size_t state_token_capacity);

struct DeepSeekV3RouteSelection {
  std::vector<float> sigmoid_scores;
  std::vector<float> selection_scores;
  std::vector<std::size_t> selected_groups;
  std::vector<std::size_t> selected_expert_ids;
  std::vector<float> contribution_scores;
  std::vector<float> selected_expert_weights;
};

struct DeepSeekV3RouteScratch {
  std::vector<std::pair<float, std::size_t>> group_candidates;
  std::vector<std::pair<float, std::size_t>> group_local_candidates;
  std::vector<std::pair<float, std::size_t>> expert_candidates;
  std::vector<std::uint8_t> admitted_groups;
};

void select_deepseek_v3_routes_into(std::span<const float> router_logits,
                                    std::span<const float> correction_bias,
                                    const DeepSeekV3ResolvedConfig &config,
                                    DeepSeekV3RouteSelection &result,
                                    DeepSeekV3RouteScratch &scratch);

DeepSeekV3RouteSelection
select_r10_2a_deepseek_v3_routes(std::span<const float> router_logits,
                                 std::span<const float> correction_bias,
                                 const DeepSeekV3ResolvedConfig &config);

struct DeepSeekV3LayerTrace {
  std::size_t layer = 0;
  DeepSeekV3LayerKind kind = DeepSeekV3LayerKind::Dense;
  std::vector<float> input_normalized;
  std::vector<float> query_compressed;
  std::vector<float> query_normalized;
  std::vector<float> query_nonrotary;
  std::vector<float> query_rotary_unrotated;
  std::vector<float> query_rotary;
  std::vector<float> compressed_latent;
  std::vector<float> normalized_latent;
  std::vector<float> rotary_key_unrotated;
  std::vector<float> rotary_key;
  std::vector<float> attention_context;
  std::vector<float> attention_output;
  std::vector<float> attention_residual;
  std::vector<float> post_attention_normalized;
  std::vector<float> router_logits;
  DeepSeekV3RouteSelection routing;
  std::vector<std::vector<float>> routed_expert_contributions;
  std::vector<float> routed_expert_merge;
  std::vector<float> shared_expert_output;
  std::vector<float> mlp_output;
  std::vector<float> layer_output;
};

struct DeepSeekV3ModelExecutionResult {
  std::size_t prefix_tokens = 0;
  std::size_t rows = 0;
  std::vector<float> embedding;
  std::vector<DeepSeekV3LayerTrace> layers;
  std::vector<float> final_normalized;
  std::vector<float> logits;
  std::vector<int> argmax_tokens;
  std::vector<OperationKind> publications;
  std::size_t observed_workspace_float_capacity = 0;
  std::size_t observed_expert_selection_capacity = 0;
  std::size_t observed_logit_float_capacity = 0;
};

class PreparedCpuFloat32DeepSeekV3Layer {
public:
  class Impl;
  explicit PreparedCpuFloat32DeepSeekV3Layer(std::shared_ptr<Impl> impl);
  ~PreparedCpuFloat32DeepSeekV3Layer();
  PreparedCpuFloat32DeepSeekV3Layer(const PreparedCpuFloat32DeepSeekV3Layer &) =
      delete;
  PreparedCpuFloat32DeepSeekV3Layer &
  operator=(const PreparedCpuFloat32DeepSeekV3Layer &) = delete;
  const ModelExecutionTensorBinding &output() const noexcept;
  std::size_t logical_workspace_float_count() const;
  std::size_t logical_expert_selection_count() const;

private:
  std::shared_ptr<Impl> impl_;
  friend class CpuFloat32DeepSeekV3LayerExecutor;
};

class CpuFloat32DeepSeekV3LayerExecutor {
public:
  void execute(const PreparedCpuFloat32DeepSeekV3Layer &) const noexcept;
};

std::shared_ptr<const PreparedCpuFloat32DeepSeekV3Layer>
prepare_cpu_float32_deepseek_v3_layer(
    std::shared_ptr<const DeepSeekV3ModelPackage> package, std::size_t layer,
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
    std::shared_ptr<DeepSeekV3MlaState> state, std::size_t prefix,
    std::size_t rows, DeepSeekV3LayerTrace *trace);

DeepSeekV3ModelExecutionResult execute_r10_2a_deepseek_v3_model(
    std::shared_ptr<const DeepSeekV3ModelPackage> package,
    std::span<const int> token_ids, std::shared_ptr<DeepSeekV3MlaState> state,
    DeepSeekV3ExecutionLimits limits, OperationDriver &driver);

} // namespace vulformer
