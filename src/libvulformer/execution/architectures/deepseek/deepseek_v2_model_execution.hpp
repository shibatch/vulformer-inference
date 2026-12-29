#pragma once

#include "execution/architectures/deepseek/deepseek_mla_state.hpp"
#include "execution/architectures/deepseek/deepseek_v2_model_package.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vulformer {

enum class OperationKind;
class OperationDriver;

struct DeepSeekV2MlaErrorPolicy {
  [[noreturn]] static void invalid(const std::string &diagnostic) {
    if (diagnostic == "invalid compact MLA state geometry")
      throw DeepSeekV2Invalid("invalid DeepSeek V2 MLA state geometry");
    if (diagnostic == "compact MLA state capacity exceeded")
      throw DeepSeekV2Invalid("DeepSeek V2 MLA state capacity exceeded");
    if (diagnostic == "invalid compact MLA candidate step")
      throw DeepSeekV2Invalid("invalid DeepSeek V2 MLA candidate step");
    if (diagnostic == "compact MLA candidate step is incomplete")
      throw DeepSeekV2Invalid("DeepSeek V2 MLA candidate step is incomplete");
    if (diagnostic == "compact MLA latent index is out of range")
      throw DeepSeekV2Invalid("DeepSeek V2 MLA latent index is out of range");
    if (diagnostic == "compact MLA rotary index is out of range")
      throw DeepSeekV2Invalid("DeepSeek V2 MLA rotary index is out of range");
    throw DeepSeekV2Invalid("DeepSeek V2 " + diagnostic);
  }
};

using DeepSeekV2MlaStateGeometry = DeepSeekMlaStateGeometry;
using DeepSeekV2MlaState = BasicDeepSeekMlaState<DeepSeekV2MlaErrorPolicy>;

struct DeepSeekV2ExecutionRequirements {
  std::size_t state_float_capacity = 0;
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
};

struct DeepSeekV2ExecutionLimits {
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
};

DeepSeekV2ExecutionRequirements
plan_r10_1a_deepseek_v2_execution(const DeepSeekV2ResolvedConfig &config,
                                  std::size_t rows, std::size_t prefix_tokens,
                                  std::size_t state_token_capacity);

void select_r10_1a_deepseek_v2_routes(
    std::span<const float> router_logits, std::size_t routed_expert_count,
    std::size_t selected_expert_count, bool normalize_selected_probabilities,
    float scaling_factor, std::span<std::size_t> selected_expert_ids,
    std::span<float> selected_expert_weights);

struct DeepSeekV2LayerTrace {
  std::size_t layer = 0;
  DeepSeekV2LayerKind kind = DeepSeekV2LayerKind::Dense;
  std::vector<float> input_normalized;
  std::vector<float> query_nonrotary;
  std::vector<float> query_rotary;
  std::vector<float> compressed_latent;
  std::vector<float> normalized_latent;
  std::vector<float> rotary_key;
  std::vector<float> attention_context;
  std::vector<float> attention_output;
  std::vector<float> attention_residual;
  std::vector<float> post_attention_normalized;
  std::vector<float> router_logits;
  std::vector<std::size_t> selected_expert_ids;
  std::vector<float> selected_expert_weights;
  std::vector<float> routed_expert_merge;
  std::vector<float> shared_expert_output;
  std::vector<float> mlp_output;
  std::vector<float> layer_output;
};

struct DeepSeekV2ModelExecutionResult {
  std::size_t prefix_tokens = 0;
  std::size_t rows = 0;
  std::vector<float> embedding;
  std::vector<DeepSeekV2LayerTrace> layers;
  std::vector<float> final_normalized;
  std::vector<float> logits;
  std::vector<int> argmax_tokens;
  std::vector<OperationKind> publications;
};

class PreparedCpuFloat32DeepSeekV2Layer {
public:
  class Impl;
  explicit PreparedCpuFloat32DeepSeekV2Layer(std::shared_ptr<Impl> impl);
  ~PreparedCpuFloat32DeepSeekV2Layer();
  PreparedCpuFloat32DeepSeekV2Layer(const PreparedCpuFloat32DeepSeekV2Layer &) =
      delete;
  PreparedCpuFloat32DeepSeekV2Layer &
  operator=(const PreparedCpuFloat32DeepSeekV2Layer &) = delete;
  const ModelExecutionTensorBinding &output() const noexcept;

private:
  std::shared_ptr<Impl> impl_;
  friend class CpuFloat32DeepSeekV2LayerExecutor;
};

class CpuFloat32DeepSeekV2LayerExecutor {
public:
  void execute(const PreparedCpuFloat32DeepSeekV2Layer &) const noexcept;
};

std::shared_ptr<const PreparedCpuFloat32DeepSeekV2Layer>
prepare_cpu_float32_deepseek_v2_layer(
    std::shared_ptr<const DeepSeekV2ModelPackage> package, std::size_t layer,
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
    std::shared_ptr<DeepSeekV2MlaState> state, std::size_t prefix,
    std::size_t rows, DeepSeekV2LayerTrace *trace);

DeepSeekV2ModelExecutionResult execute_r10_1a_deepseek_v2_model(
    std::shared_ptr<const DeepSeekV2ModelPackage> package,
    std::span<const int> token_ids, std::shared_ptr<DeepSeekV2MlaState> state,
    DeepSeekV2ExecutionLimits limits, OperationDriver &driver);

} // namespace vulformer
