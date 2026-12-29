#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "attention/attention_execution_domain.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class SingleGpuRetainedCommandCache;

enum class TransformerAttentionProviderKind {
  CpuResidentM9M17,
  VulkanMirroredCorrectness,
  GpuResidentPaged,
};

struct TransformerAttentionProviderObservation {
  TransformerAttentionProviderKind kind =
      TransformerAttentionProviderKind::CpuResidentM9M17;
  bool production_eligible = false;
  bool candidate_publication_after_output_bridge = false;
  RequestId request;
  std::uint64_t transaction = 0;
  std::uint64_t request_epoch = 0;
  int layer = -1;
  int candidate_begin = 0;
  int candidate_end = 0;
  // Distinguishes current candidates from mapped, already resident KV pages.
  bool candidate_is_page_resident = false;
  int query_rows = 0;
  int query_heads = 0;
  int kv_heads = 0;
  int key_head_dimension = 0;
  int value_head_dimension = 0;
  PagedAttentionExecutionDomain execution_domain;
  CpuExecutionGroupIdentity group_identity;
  KvPageResidencyTier residency = KvPageResidencyTier::Cpu;
  KvPageBackingKind backing = KvPageBackingKind::CpuRam;
  std::uint64_t summary_algebra_identity = 0;
  std::uint64_t summary_algebra_revision = 0;
  std::uint64_t output_storage_identity = 0;
  std::size_t output_offset_bytes = 0;
  std::size_t output_size_bytes = 0;
  std::uint64_t query_storage_identity = 0;
  std::size_t query_offset_bytes = 0;
  std::size_t query_size_bytes = 0;
  std::uint64_t candidate_key_storage_identity = 0;
  std::size_t candidate_key_offset_bytes = 0;
  std::size_t candidate_key_size_bytes = 0;
  std::uint64_t candidate_value_storage_identity = 0;
  std::size_t candidate_value_offset_bytes = 0;
  std::size_t candidate_value_size_bytes = 0;
  std::size_t visible_pages = 0;
  std::size_t tiles = 0;
  std::size_t summaries = 0;
  std::size_t reductions = 0;
  // Evaluation-covered providers retain logical GPU settlement but own no
  // independently admitted CPU execution group or completion record.
  bool covering_completion_only = false;
  std::size_t runnable_groups = 0;
  std::size_t runnables = 0;
  std::size_t completion_records = 0;
  std::size_t committed_page_h2d_transfers = 0;
  std::size_t committed_page_h2d_bytes = 0;
  std::size_t retained_committed_page_bytes = 0;
  std::size_t summary_workspace_bytes = 0;
  int latent_rotary_dimension = 0;
};

void validate_transformer_attention_provider_for_production(
    const TransformerAttentionProviderObservation &observation);

class PreparedTransformerAttentionProvider {
public:
  class Impl;
  PreparedTransformerAttentionProvider() noexcept;
  explicit PreparedTransformerAttentionProvider(std::unique_ptr<Impl>) noexcept;
  PreparedTransformerAttentionProvider(
      const PreparedTransformerAttentionProvider &) = delete;
  PreparedTransformerAttentionProvider &
  operator=(const PreparedTransformerAttentionProvider &) = delete;
  PreparedTransformerAttentionProvider(
      PreparedTransformerAttentionProvider &&) noexcept;
  PreparedTransformerAttentionProvider &
  operator=(PreparedTransformerAttentionProvider &&) noexcept;
  ~PreparedTransformerAttentionProvider();

  explicit operator bool() const noexcept;
  const TransformerAttentionProviderObservation &observation() const noexcept;
  void submit() noexcept;
  // A retained CPU boundary owns one private producer and disjoint member
  // summaries. Admit every member before waiting, then associate out-of-order
  // completions with their exact group. Publication remains with the caller.
  static void execute_cpu_cohort(
      std::span<PreparedTransformerAttentionProvider> members) noexcept;
  bool compiled_decode_cohort_eligible() const noexcept;
  // Preflights the resident candidate/attention pair without changing its
  // lifecycle. Evaluation-wide recording uses this to prove every layer
  // before any member relinquishes execution authority.
  bool ready_for_gpu_transformer_composition(
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::size_t available_command_slots) const noexcept;
  std::size_t gpu_transformer_composition_command_count() const noexcept;
  // Appends and closes the resident candidate/attention commands for one
  // complete Transformer-layer submission. Float32 Performance and
  // Correctness resident providers are eligible; a shared alias contributes
  // no candidate-copy command, while CPU and compact-MLA retain their
  // existing submission boundary.
  bool prepare_gpu_transformer_composition(
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::vector<vk::CommandBuffer> &commands) noexcept;
  // Encodes candidate copies and attention into an evaluation-owned primary
  // while retaining the same provider publication and cancellation owners.
  // Called by a retained owner before it opens the primary recording lane.
  // Compiled-attention writers already belong to their compiled secondary.
  // Returns conversion operation indices consumed after operation_offset.
  std::size_t prepare_retained_gpu_compute(
      std::vector<VulkanRetainedComputeCommand> &commands,
      const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache> &cache = {},
      SingleGpuRetainedCommandCache *conversion_cache = nullptr,
      std::size_t operation_offset = 0);
  bool replay_gpu_transformer_composition(
      const std::shared_ptr<VulkanRuntime> &runtime,
      vk::CommandBuffer command) noexcept;
  // Forms and records one constrained physical decode-attention command while
  // preserving the members' request-local candidate and provider lifecycles.
  static bool try_form_gpu_decode_cohort(
      std::span<PreparedTransformerAttentionProvider *> members,
      SingleGpuCompiledDecodeAttention *compiled = nullptr,
      const TensorHandle *parameters = nullptr, bool *compiled_built = nullptr,
      bool *compiled_reused = nullptr, bool *compiled_candidate_write = nullptr,
      std::size_t parameter_row = 0,
      const VulkanBufferSlice *fallback_arguments = nullptr,
      const VulkanBufferSlice *parameter_root = nullptr) noexcept;
  static bool replay_gpu_decode_cohort_composition(
      std::span<PreparedTransformerAttentionProvider *> members,
      const std::shared_ptr<VulkanRuntime> &runtime,
      vk::CommandBuffer command,
      std::optional<SingleGpuCompiledDecodeAttention::DiagnosticQueries>
          phase_queries = {}) noexcept;
  static bool compiled_gpu_decode_cohort_matches(
      std::span<PreparedTransformerAttentionProvider *> members,
      const SingleGpuCompiledDecodeAttention &compiled) noexcept;
  static void adopt_retained_gpu_decode_cohort_composition(
      std::span<PreparedTransformerAttentionProvider *> members) noexcept;
  static bool prepare_gpu_decode_cohort_composition(
      std::span<PreparedTransformerAttentionProvider *> members,
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::vector<vk::CommandBuffer> &commands) noexcept;
  // Binds the prepared commands to the exact later Transformer fence, then
  // admits the existing M17 Runnable.  That Runnable waits the covering fence
  // and keeps candidate publication and ready-route delivery completion-gated.
  void submit_gpu_transformer_composition(
      const VulkanQueueSubmissionIdentity &submission,
      bool admit_completion = true) noexcept;
  // Admits a composition whose GPU commands were already bound to the shared
  // evaluation fence. Logical layer order controls this bounded CPU record.
  void admit_submitted_gpu_transformer_composition() noexcept;
  void settle() noexcept;
  void settle(CpuCompletionRecord completion) noexcept;
  // Settles an unadmitted evaluation member from the first member's typed
  // covering proof. No CPU provider group is admitted or acknowledged.
  void settle_gpu_transformer_composition_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  // Cancellation before the aggregate observer publishes its covering proof
  // waits the already-submitted shared fence directly. This cold path keeps
  // covering-only providers free of a prebuilt CPU Runnable.
  void settle_gpu_transformer_composition_direct() noexcept;
  const VulkanQueueCompletionAuthority &
  gpu_transformer_composition_completion() const noexcept;
  // Exposes only retained physical scratch so later dependency-ordered layers
  // can bind it without another heap allocation.
  std::shared_ptr<TensorStorage>
  gpu_transformer_composition_workspace() const noexcept;
  void publish_and_acknowledge() noexcept;
  // Cancellation intent is observable by a submitted GPU copy before it can
  // publish the candidate; CPU providers retain their existing cancellation.
  void request_cancel() noexcept;
  // A unit may move its provider to the declared-wait owner. This shared
  // intent remains reachable by scheduler cancellation during that wait.
  std::shared_ptr<std::atomic<bool>> gpu_cancel_intent() const noexcept;
  void cancel() noexcept;

private:
  std::unique_ptr<Impl> impl_;
};

PreparedTransformerAttentionProvider prepare_cpu_resident_attention_provider(
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> attention,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionGroupIdentity group_identity,
    PagedAttentionExecutionDomain execution_domain,
    std::uint64_t request_epoch);

// Semantic GPU selection retains only the one-shot transaction and physical
// reservation; backend preparation supplies the produced device tensors.
struct GpuResidentTransformerAttentionPlan {
  std::shared_ptr<RequestPagedKvLayerGrants> grants;
  std::shared_ptr<RequestPagedKvReservationAuthority> reservation;
  CpuFloat32PagedCachedAttentionConfig config;
  std::shared_ptr<const ResidentPagedAttentionTaskPlan> task_plan;
  std::shared_ptr<const std::vector<int>> image_block_ends = {};

  // Concrete provider identity is resolved only at the Vulkan physical
  // boundary, keeping semantic preparation free of provider RTTI edges.
  std::shared_ptr<VulkanKvRequestReservation> vulkan_reservation() const;
};

// Transfers the immutable semantic layer's writer/reader grants together.
// Both fallible GPU preparations finish before either operation is admitted.
struct GpuResidentTransformerAttentionPreparation {
  std::shared_ptr<RequestPagedKvLayerGrants> grants;
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  CpuFloat32PagedCachedAttentionConfig config;
  std::vector<int> positions;
  TensorHandle queries;
  TensorHandle keys;
  TensorHandle values;
  TensorHandle output;
  std::shared_ptr<VulkanRuntime> runtime;
  std::uint64_t request_epoch = 0;
  std::uint64_t operation = 0;
  // Model-owned resident score sinks are optional; their storage outlives the
  // request provider and is never copied as part of KV candidate publication.
  std::optional<TensorHandle> attention_sinks;
  std::shared_ptr<TensorStorage> shared_summary_storage;
  ComputationMode computation_mode = ComputationMode::Correctness;
  bool evaluation_owned_fence = false;
  bool defer_decode_cohort_dispatch = false;
  bool covering_completion_only = false;
  std::optional<SingleGpuResidentLatentAttentionLayout> latent_layout;
  // The backend may opt into the fixed-page prefill row-batch candidate.
  // Decode and nonmatching causal rows still use their existing dispatches.
  bool batch_prefill_rows = false;
  std::optional<VulkanBufferSlice> invocation_arguments;
  std::optional<VulkanBufferSlice> candidate_invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;
  std::shared_ptr<const ResidentPagedAttentionTaskPlan> task_plan;
  std::shared_ptr<const std::vector<int>> image_block_ends = {};
  std::optional<SingleGpuResidentSelectedAttention> selected_attention;
};

// Carries one DeepSeek compact candidate and its page-native reader into the
// same M17 copy, declared-wait, cancellation, and settlement owner as ordinary
// resident attention. The immutable KV-B weight is borrowed through its
// TensorHandle storage until the prepared provider has settled.
struct GpuResidentCompactMlaAttentionPreparation {
  std::shared_ptr<RequestPagedKvLayerGrants> grants;
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  CpuFloat32PagedCachedAttentionConfig config;
  int nonrotary_query_width = 0;
  int rotary_width = 0;
  std::vector<int> positions;
  TensorHandle queries;
  TensorHandle rotary_queries;
  TensorHandle kv_b_weight;
  TensorHandle keys;
  TensorHandle values;
  TensorHandle output;
  std::shared_ptr<VulkanRuntime> runtime;
  std::uint64_t request_epoch = 0;
  std::uint64_t operation = 0;
  bool evaluation_owned_fence = false;
};

PreparedTransformerAttentionProvider prepare_gpu_resident_attention_provider(
    GpuResidentTransformerAttentionPreparation preparation,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity);

PreparedTransformerAttentionProvider
prepare_gpu_resident_compact_mla_attention_provider(
    GpuResidentCompactMlaAttentionPreparation preparation,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity);

PreparedTransformerAttentionProvider prepare_cpu_resident_attention_provider(
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> attention,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity,
    PagedAttentionExecutionDomain execution_domain,
    std::uint64_t request_epoch);

} // namespace vulformer

#endif
