#pragma once

#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_paged_attention.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_embedding_finalization_coroutine.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_layer_coroutine.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <array>

namespace vulformer {

struct Gemma4CachedLayerTensors {
  CpuFloat32Gemma4PagedAttentionWorkspace attention;
  ModelExecutionTensorBinding attention_residual;
  CpuFloat32DenseFfnWorkspace ffn;
  ModelExecutionTensorBinding ffn_residual;
  CpuFloat32Gemma4PleWorkspace ple;
  ModelExecutionTensorBinding output;
};

struct Gemma4CachedStepTensors {
  ModelExecutionTensorBinding embedding_output;
  std::vector<Gemma4CachedLayerTensors> layers;
  ModelExecutionTensorBinding ple_conditioning;
  CpuFloat32Gemma4PleConditioningWorkspace ple_conditioning_scratch;
  ModelExecutionTensorBinding final_norm;
  ModelExecutionTensorBinding logits;
};

class Gemma4CachedModelExecutionPlan {
public:
  Gemma4CachedModelExecutionPlan(
      std::shared_ptr<const Gemma4DenseModelPackage> model,
      std::shared_ptr<RequestPagedKvState> paged_kv,
      ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
      Gemma4CachedStepTensors tensors
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<VulkanKvRequestReservation> gpu_reservation = {}
#endif
      );
  ~Gemma4CachedModelExecutionPlan();
  Gemma4CachedModelExecutionPlan(const Gemma4CachedModelExecutionPlan &) =
      delete;
  Gemma4CachedModelExecutionPlan &
  operator=(const Gemma4CachedModelExecutionPlan &) = delete;

  const std::shared_ptr<RequestPagedKvState> &paged_kv_state() const noexcept;
  const TensorHandle &terminal_logits() const noexcept;
  // Reports the exact retained and conversion storage owned by this plan.
  const Gemma4DenseActivationStorageObservation &
  activation_storage_observation() const noexcept;
  std::size_t layer_count() const noexcept;
  bool ple_enabled() const noexcept;
  std::span<const int> cache_positions() const noexcept;
  const std::shared_ptr<const PreparedCpuFloat32Gemma4PagedAttentionEnvelope> &
  layer_attention(std::size_t layer) const;
  std::unique_ptr<ModelExecutionRequestRuntimeController>
  take_request_progression();
  const PreparedArchitectureSemanticProgram &semantic_program() const noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  // Resolves the Gemma 4-owned attention and PLE layer sequence into the
  // typed views consumed by the common completed decode mechanism.
  std::vector<TransformerVulkanDecodeLayerView> make_vulkan_decode_layers(
      std::span<const ServingOperation> operations) const;
  const ModelExecutionTensorBinding &final_output() const noexcept;
#endif
  void validate_commit_preflight() const;
  void commit_prevalidated() noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer
