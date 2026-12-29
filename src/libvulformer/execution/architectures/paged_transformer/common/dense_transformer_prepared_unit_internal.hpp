#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_semantic_plan.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple_conditioning.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/cpu_ple_workspace.hpp"
#include "execution/cpu_provider/cpu_routed_workspace.hpp"
#include "transformer_gated_delta_workspace.hpp"
#include "transformer_mla_cpu_workspace.hpp"
#include "transformer_recurrent_state.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/transformer_attention_provider.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace vulformer {

class PreparedCpuFloat32EmbeddingLookup;

struct Qwen4CpuIndexedAttention {
  RequestPagedKvLayerAuthorization authorization;
  CpuFloat32PagedCachedAttentionConfig config;
  PreparedQwen4CpuIndexer indexer;
  std::vector<float> query;
  std::vector<Qwen4SparseSelection::Candidate> candidates;
  std::vector<std::size_t> selected;
};

struct Qwen4CpuPleWorkspace {
  ModelExecutionTensorBinding embedding;
  Qwen4PleWorkspace scratch;
  ModelExecutionTensorBinding conditioned;
  std::shared_ptr<const std::vector<std::int64_t>> tokens;
};

struct DenseTransformerLayerWorkspace {
  ModelExecutionTensorBinding input_norm;
  ModelExecutionTensorBinding query;
  ModelExecutionTensorBinding key;
  ModelExecutionTensorBinding value;
  ModelExecutionTensorBinding rotary_query;
  ModelExecutionTensorBinding rotary_key;
  std::optional<CpuFloat32PagedCachedAttentionWorkspace> paged;
  ModelExecutionTensorBinding context;
  ModelExecutionTensorBinding merged;
  ModelExecutionTensorBinding projected;
  ModelExecutionTensorBinding attention_residual;
  ModelExecutionTensorBinding ffn_norm;
  ModelExecutionTensorBinding gate;
  ModelExecutionTensorBinding up;
  ModelExecutionTensorBinding product;
  ModelExecutionTensorBinding down;
  ModelExecutionTensorBinding output;
  // A step's routed layers borrow one arena. E02 and acknowledged physical
  // completion prevent cross-layer overlap; concurrent steps own separate
  // arenas.
  std::shared_ptr<CpuRoutedWorkspace> routed;
  std::shared_ptr<TransformerMlaCpuWorkspace> mla;
  // The current layer borrows the step's PLE tail bank until physical
  // settlement.
  std::shared_ptr<CpuPleWorkspace> ple;
  std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> cpu_ple;
  std::shared_ptr<TransformerGatedDeltaWorkspace> gated_delta;
  // Full-attention gated Q sources have an additional per-head gate plane;
  // ordinary paged profiles allocate neither view.
  std::optional<ModelExecutionTensorBinding> raw_gated_query;
  std::optional<ModelExecutionTensorBinding> query_gate;
  std::optional<Qwen4CpuPleWorkspace> qwen4_ple;
  std::unique_ptr<Qwen4CpuIndexedAttention> qwen4_indexed_attention;
  const TransformerRecurrentState::Layer *qwen4_layer_history = nullptr;
  TransformerRecurrentState::PrefixCheckpoints *verification_checkpoints = nullptr;
#ifdef VULFORMER_ENABLE_VULKAN
  // Host-only next-chunk geometry; no page, grant or device allocation pin.
  std::shared_ptr<const ResidentPagedAttentionTaskPlan> gpu_attention_tasks;
#endif

};

enum class PreparedDenseTransformerUnitKind {
  Embedding,
  Layer,
  Finalization,
};

#ifdef VULFORMER_ENABLE_VULKAN

// Pins the exact physical reservation and one-shot grants while the semantic
// unit is carried to Vulkan lowering. No CPU attention plan coexists with it.
using DenseTransformerGpuAttentionPlan = GpuResidentTransformerAttentionPlan;
#endif

// Paged layers select exactly one provider plan. A direct recurrent layer
// instead retains its exact recurrent-step lease with monostate here; CPU and
// GPU paged authority cannot be retained together.
using DenseTransformerAttentionPlan =
    std::variant<std::monostate,
                 std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
#ifdef VULFORMER_ENABLE_VULKAN
                 ,
                 DenseTransformerGpuAttentionPlan
#endif
                 >;

struct PreparedDenseTransformerUnit::Impl {
#ifdef VULFORMER_ENABLE_VULKAN
  // Declared first so buffers stay in weight role through every prepared
  // command/operand owned below, including a reader retained past its plan.
  std::shared_ptr<VulkanKvWeightReadLease> weight_readers;
  // Existing request-local reuse, never an additional workspace reservation.
  bool reusable_gpu_workspace = false;
  std::vector<DenseTransformerImageEmbedding> device_image_embeddings;
  std::optional<TensorHandle> device_canvas_embeddings;
  std::optional<TensorHandle> qwen4_draft_device_residual;
  bool image_prefill = false;
#endif
  PreparedDenseTransformerUnitKind kind =
      PreparedDenseTransformerUnitKind::Embedding;
  ModelExecutionRequestId request_id;
  std::size_t index = 0;
  std::size_t rows = 0;
  std::vector<std::int64_t> tokens;
  std::shared_ptr<const DenseTransformerExecutionModel> model;
  const ModelExecutionTensorBinding *input = nullptr;
  const ModelExecutionTensorBinding *result = nullptr;
  std::shared_ptr<ModelExecutionTensorBinding> owned_result;
  std::shared_ptr<DenseTransformerLayerWorkspace> workspace;
  DenseTransformerAttentionPlan attention_plan;
  std::shared_ptr<TransformerRecurrentStep> recurrent_step;
  std::shared_ptr<TransformerRecurrentStep> qwen4_auxiliary_step;
  std::shared_ptr<const std::vector<std::int64_t>> qwen4_ple_tokens;
  std::shared_ptr<Qwen4ResidualMixWorkspace> qwen4_mix;
  std::optional<ModelExecutionTensorBinding> qwen4_embedding;
  std::shared_ptr<const PreparedQwen4CpuMtpInput> qwen4_draft_input;
  std::shared_ptr<ModelExecutionTensorBinding> final_norm;
  DenseTransformerOutputDemand output_demand = DenseTransformerOutputDemand::FullLogits;
  bool produces_logits() const noexcept {
    return output_demand == DenseTransformerOutputDemand::FullLogits;
  }
  bool produces_output() const noexcept {
    return output_demand != DenseTransformerOutputDemand::None;
  }
  std::vector<int> positions;
  std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> cpu_embedding;
  std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning>
      cpu_ple_conditioning;

  void validate_against(const ModelExecutionUnitTensorBindings &bindings) const;
  bool has_cpu_attention() const noexcept {
    const auto *value = std::get_if<
        std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>>(&attention_plan);
    return value && bool(*value);
  }
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
  cpu_attention() const {
    const auto *value = std::get_if<
        std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>>(
        &attention_plan);
    if (!value || !*value)
      throw std::logic_error("dense Transformer layer is not CPU-backed");
    return *value;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  const DenseTransformerGpuAttentionPlan *gpu_attention() const noexcept {
    return std::get_if<DenseTransformerGpuAttentionPlan>(&attention_plan);
  }
#endif
};

} // namespace vulformer
