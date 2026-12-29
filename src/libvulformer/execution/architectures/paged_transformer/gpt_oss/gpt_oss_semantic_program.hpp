#pragma once

#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace vulformer {

class PreparedGptOssM17Unit {
public:
  virtual ~PreparedGptOssM17Unit() = default;
  virtual void
  validate_against(const ModelExecutionUnitTensorBindings &) const = 0;
  virtual const ModelExecutionTensorBinding &output() const noexcept = 0;
  virtual std::size_t unit_index() const noexcept = 0;
};

enum class GptOssSemanticRepresentation {
  Float32,
  PackedMxfp4,
};

struct GptOssSemanticModelPolicy {
  std::size_t hidden_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t sliding_window = 0;
  float rms_norm_epsilon = 0.0F;
  float rope_theta = 0.0F;
  float rope_factor = 0.0F;
  float rope_beta_fast = 0.0F;
  float rope_beta_slow = 0.0F;
  std::size_t original_context_length = 0;
  bool rope_truncate = false;
  bool attention_bias = false;
  bool attention_sinks = true;
  std::size_t intermediate_width = 0;
  float swiglu_limit = 0.0F;
  std::size_t vocabulary_size = 0;
  bool tied_embeddings = false;
};

struct GptOssSemanticLayerPolicy {
  std::size_t layer_index = 0;
  GptOssAttentionKind attention = GptOssAttentionKind::Full;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  std::size_t expert_count = 0;
  std::size_t experts_per_token = 0;
};

// Owns only the GPT-OSS model-unit sequence and its sealed E08 bindings.  The
// prepared unit implementations remain representation-specific, but this
// owner receives no scheduler, provider, KV-transaction, or service authority.
class GptOssSemanticProgram {
public:
  GptOssSemanticProgram(
      ModelExecutionRequestId request_id, const GptOssResolvedConfig &config,
      GptOssSemanticRepresentation representation,
      std::span<const int> logical_to_physical,
      std::vector<ModelExecutionUnitTensorBindings> bindings,
      std::vector<std::shared_ptr<const PreparedGptOssM17Unit>> units);
  ~GptOssSemanticProgram();
  GptOssSemanticProgram(const GptOssSemanticProgram &) = delete;
  GptOssSemanticProgram &operator=(const GptOssSemanticProgram &) = delete;
  GptOssSemanticProgram(GptOssSemanticProgram &&) = delete;
  GptOssSemanticProgram &operator=(GptOssSemanticProgram &&) = delete;

  std::unique_ptr<ModelExecutionRequestRuntimeController> take_progression();
  std::vector<PendingModelOperation>
  prepare_first_operations(ModelExecutionRequestRuntimeController &) const;
  void start_current_unit(ModelExecutionRequestRuntimeController &) const;

  GptOssSemanticRepresentation representation() const noexcept;
  const GptOssSemanticModelPolicy &model_policy() const noexcept;
  std::span<const GptOssSemanticLayerPolicy> layers() const noexcept;
  std::span<const int> logical_to_physical() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer
