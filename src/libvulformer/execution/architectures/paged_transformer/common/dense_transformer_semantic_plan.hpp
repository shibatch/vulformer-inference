#pragma once

#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "transformer_execution_description.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "execution/protocol/projected_image_embedding.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vulformer {

class DenseTransformerExecutionModel;
class ModelExecutionRequestRuntimeController;
class PreparedArchitectureSemanticProgram;
class RequestPagedKvState;
class TransformerRecurrentState;
struct DenseTransformerLayerWorkspace;
#ifdef VULFORMER_ENABLE_VULKAN
class VulkanKvRequestReservation;
class VulkanKvWeightReadLease;
#endif

// Reports the storage and bounded conversion resources retained by one step.
struct DenseTransformerActivationStorageObservation {
  ActivationStorageMode mode = ActivationStorageMode::Float32;
  std::size_t retained_activation_elements = 0;
  std::size_t retained_activation_bytes = 0;
  std::size_t conversion_scratch_float_elements = 0;
  // Persistent merge/probability/weight banks, independent of activation dtype.
  std::size_t cpu_routed_float32_workspace_elements = 0;
  // Additional selected projection/head banks, shared across settled layers.
  std::size_t cpu_mla_float32_workspace_elements = 0;
  std::size_t final_logit_float_elements = 0;
  // Selected recurrence banks and full-attention query gates, independent of
  // the ordinary activation representation and paged softmax scratch.
  std::size_t additional_cpu_attention_float32_workspace_elements = 0;
};

class PreparedDenseTransformerUnit final {
public:
  struct Impl;

  explicit PreparedDenseTransformerUnit(
      std::shared_ptr<const Impl> implementation);
  ~PreparedDenseTransformerUnit();
  PreparedDenseTransformerUnit(const PreparedDenseTransformerUnit &) = delete;
  PreparedDenseTransformerUnit &
  operator=(const PreparedDenseTransformerUnit &) = delete;

  const ModelExecutionTensorBinding &output() const noexcept;
  std::size_t unit_index() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &bindings) const;
#ifdef VULFORMER_ENABLE_VULKAN
  // Post-submit host work only. The current plan keeps its immutable snapshot;
  // the settled next step may consume the request's reusable workspace hint.
  bool prepare_next_gpu_attention_tasks() const;
#endif
  const Impl &physical_work() const noexcept;

private:
  std::shared_ptr<const Impl> impl_;
};

enum class DenseTransformerStepProgression {
  Committed,
  PrefillSuccessor,
  DraftVerification,
};

// The dependency-free portion of a future prefill step. Optional host bindings
// and attention task plans for GPU-only execution own host metadata, never
// a KV transaction or physical page view. The execution owner rechecks prefix
// and placement.
class DenseTransformerAheadInput final {
public:
  struct Consumed {
    std::vector<std::int64_t> tokens;
    std::vector<int> positions;
    std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
        host_layer_bindings;
    bool prepared_host_bindings_here = false;
  };
  DenseTransformerAheadInput(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      ModelExecutionRequestId request_id, int logical_begin,
      std::vector<std::int64_t> tokens,
      bool prepare_layer_bindings = false,
      std::uint64_t placement_generation = 0,
      bool defer_layer_binding_preparation = false,
      int gpu_tokens_per_page = 0);

  std::span<const int> logical_positions() const noexcept { return positions_; }
  std::span<const std::int64_t> tokens() const noexcept { return tokens_; }
  bool has_prepared_layer_bindings() const noexcept {
    return binding_preparation_.load(std::memory_order_acquire) ==
           BindingPreparation::Ready;
  }
  void discard_layer_bindings() noexcept {
    // A concurrent preparer may still finish its private allocation. Keep its
    // lifetime, but prevent publication/use; no consumer reads that payload.
    auto state = binding_preparation_.load(std::memory_order_acquire);
    while (state != BindingPreparation::Consumed &&
           !binding_preparation_.compare_exchange_weak(
               state, BindingPreparation::Disabled,
               std::memory_order_acq_rel)) {}
  }
  // Called by the current physical claim after GPU submission, or by the
  // settled consumer when that route did not submit. Owns host bindings only.
  bool layer_binding_preparation_pending() const noexcept {
    return binding_preparation_.load(std::memory_order_acquire) ==
           BindingPreparation::Pending;
  }
  bool prepare_pending_layer_bindings(
      void *test_only_context = nullptr,
      void (*test_only_before_publish)(void *) noexcept = nullptr);
  // A later ready-row decision may select a shorter prefix than speculation.
  // Validate the actual authorized history frontier; a wavefront successor
  // uses the same next-step boundary as DenseTransformerStepPlan. This hint
  // never grants a transaction or reads unpublished layer contents.
  // Shape-dependent workspaces are reusable only for the exact prepared size.
  Consumed take_for(const DenseTransformerExecutionModel &model,
                    ModelExecutionRequestId request_id,
                    const RequestPagedKvState *paged,
                    const TransformerRecurrentState *recurrent,
                    std::span<const std::int64_t> selected_tokens,
                    DenseTransformerStepProgression progression =
                        DenseTransformerStepProgression::Committed);

private:
  std::shared_ptr<const DenseTransformerExecutionModel> model_;
  ModelExecutionRequestId request_id_;
  int logical_begin_ = 0;
  std::uint64_t placement_generation_ = 0;
  std::vector<std::int64_t> tokens_;
  std::vector<int> positions_;
  std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
      host_layer_bindings_;
  // Inputs stay immutable after construction. A single producer publishes the
  // completed vector with release; consumers copy its shared tensor bindings
  // only after acquire-Ready. Discard never mutates a published vector.
  enum class BindingPreparation {
    Disabled, Pending, Preparing, Ready, Consumed
  };
  std::atomic<BindingPreparation> binding_preparation_{
      BindingPreparation::Disabled};
  int gpu_tokens_per_page_ = 0;
};

// The draft pairs each token embedding with the residual at the same
// logical position in the target or the preceding draft evaluation.
struct Qwen4MtpIngress {
  TensorHandle residual;
};

class DenseTransformerStepPlan final {
public:
#ifdef VULFORMER_ENABLE_VULKAN
  class ReusableGpuDecodeStorage;
#endif
  DenseTransformerStepPlan(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      std::shared_ptr<RequestPagedKvState> paged_kv,
      ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
      DenseTransformerOutputDemand output_demand =
          DenseTransformerOutputDemand::FullLogits,
      std::vector<int> prepared_positions = {},
      std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
          prepared_host_layer_bindings = {},
      DenseTransformerStepProgression progression =
          DenseTransformerStepProgression::Committed,
      void *test_only_after_kv_prepare_context = nullptr,
      void (*test_only_after_kv_prepare_hook)(void *) noexcept = nullptr,
      ComputationMode computation_mode = ComputationMode::Correctness,
      std::shared_ptr<TransformerRecurrentState> recurrent_state = {},
      std::vector<DenseTransformerImageEmbedding> image_embeddings = {},
      // A complete decoder canvas carries prepared embedding rows and reads
      // prefix KV without authorization to append its projected candidates.
      std::optional<TensorHandle> read_only_canvas_embeddings = std::nullopt,
      std::optional<Qwen4MtpIngress> mtp_ingress = std::nullopt);
#ifdef VULFORMER_ENABLE_VULKAN
  // Selects Vulkan math; an optional exact reservation selects GPU KV, while
  // its absence retains CPU paged attention. Neither case allocates CPU FFN
  // banks. This constructor does not publish a production mode.
  DenseTransformerStepPlan(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      std::shared_ptr<RequestPagedKvState> paged_kv,
      ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
      std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
      bool enable_reusable_decode_storage = false,
      std::shared_ptr<ReusableGpuDecodeStorage> reusable_decode_storage = {},
      std::shared_ptr<VulkanKvWeightReadLease> weight_readers = {},
      std::vector<FixedWeightPlace> dense_layer_places = {},
      DenseTransformerOutputDemand output_demand =
          DenseTransformerOutputDemand::FullLogits,
      std::vector<int> prepared_positions = {},
      std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
          prepared_host_layer_bindings = {},
      DenseTransformerStepProgression progression =
          DenseTransformerStepProgression::Committed,
      void *test_only_after_kv_prepare_context = nullptr,
      void (*test_only_after_kv_prepare_hook)(void *) noexcept = nullptr,
      ComputationMode computation_mode = ComputationMode::Correctness,
      std::shared_ptr<TransformerRecurrentState> recurrent_state = {},
      std::vector<DenseTransformerImageEmbedding> image_embeddings = {},
      std::optional<TensorHandle> read_only_canvas_embeddings = std::nullopt,
      std::optional<Qwen4MtpIngress> mtp_ingress = std::nullopt);
  // Direct Q4.5 CPU-region preparation from one checked immutable layer plan.
  // CPU-selected layers require CPU KV until the mixed activation/attention
  // composition owner is connected; no mixed service is published here.
  DenseTransformerStepPlan(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      std::shared_ptr<RequestPagedKvState> paged_kv,
      ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
      std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
      std::vector<FixedWeightPlace> dense_layer_places,
      DenseTransformerOutputDemand output_demand =
          DenseTransformerOutputDemand::FullLogits,
      std::vector<int> prepared_positions = {},
      std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
          prepared_host_layer_bindings = {},
      DenseTransformerStepProgression progression =
          DenseTransformerStepProgression::Committed,
      ComputationMode computation_mode = ComputationMode::Correctness,
      std::shared_ptr<TransformerRecurrentState> recurrent_state = {});
#endif
  ~DenseTransformerStepPlan();
  DenseTransformerStepPlan(const DenseTransformerStepPlan &) = delete;
  DenseTransformerStepPlan &
  operator=(const DenseTransformerStepPlan &) = delete;

  std::unique_ptr<ModelExecutionRequestRuntimeController>
  take_request_progression();
  const PreparedArchitectureSemanticProgram &semantic_program() const noexcept;
  // Retains the exact prepared units associated with the E08 program. Physical
  // owners may inspect this immutable sequence, but only E02 may advance it.
  std::span<const std::shared_ptr<const PreparedDenseTransformerUnit>>
  prepared_units() const noexcept;
  std::span<const TensorHandle> prepared_output_bindings() const noexcept;
  bool read_only_canvas() const noexcept;
  // The terminal completion owner may retain this exact final norm output
  // through sampling and drafting on the settled prefix.
  TensorHandle final_normalized_activations() const;
  TensorHandle qwen4_pre_head_residual() const;
  void validate_commit_preflight() const;
  void commit_prevalidated() noexcept;
  void commit_verified_prefix(int accepted_inputs) noexcept;
  void withdraw_unsubmitted() noexcept;
  std::span<const int> logical_positions() const noexcept;
  const DenseTransformerActivationStorageObservation &
  activation_storage_observation() const noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  // Returns only the one-row GPU workspace cache created or consumed by this
  // plan. The request owner may reuse it after the step has fully settled;
  // no transaction or KV grant is retained in the cache.
  std::shared_ptr<ReusableGpuDecodeStorage>
  reusable_gpu_decode_storage() const noexcept;
#endif

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer
