#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "execution/protocol/model_execution_protocol.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class CpuPhysicalBatcher;
class PreparedDenseTransformerUnit;
class DenseTransformerAheadInput;
#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
class TransformerVulkanLayerBatchCompletionAuthority;
class LocalExecutableVulkanBackendGroup;
enum class TransformerVulkanLayerResume;

// One immutable host image per wavefront chunk. The embedding claim fills
// it before publishing the activation. Each remote owner consumes it with
// that chunk's first activation import, after retiring its previous reader.
struct DenseTransformerPleHandoff {
  ServingOperation embedding;
  TensorHandle conditioning;
};
#endif

struct DenseTransformerPhysicalMember {
  ServingOperation serving_operation;
  std::shared_ptr<const PreparedDenseTransformerUnit> prepared;
#ifdef VULFORMER_ENABLE_VULKAN
  // True only when service policy has no teacher token or complete-logit
  // observer, permitting the constrained program to return one GPU-selected
  // token instead of a vocabulary-wide host tensor. The historical field
  // name also carries GSP's configured integer-sampling result.
  bool gpu_greedy_selection = false;
  // A prefill chunk follows its request's exact scheduler/KV publication units,
  // including when the common compiler retains several units together.
  bool request_owned_prefill = false;
  // The physical claim pins its request/chunk through full settlement. Only
  // this first-layer claim prepares the future host bindings after submission.
  // Keep optional host preparation alive through concurrent successor planning.
  std::shared_ptr<DenseTransformerAheadInput> ahead_input;
  bool trace_detail = false;
  // Stable for the lifetime of the physical claim; a selected CPU result
  // join may wait after its GPU pre phase has already been submitted.
  std::atomic<bool> *cancellation_requested = nullptr;
  // Assigned once at coordinator physical-round formation, including mixed
  // CPU/GPU-KV rounds. Layer resource claims retain this serial through drain.
  std::uint64_t physical_cohort_serial = 0;
  // Deferred completion may select only part of the original layer claim.
  // A frozen GPU traversal may skip covered layers only as that full group.
  std::size_t frozen_layer_group_size = 0;
  // The complete immutable sequences accompany span entrances and CPU-KV
  // layers whose deferred post may prepare a successor. They authorize
  // physical lookahead without advancing E02 or E03; the physical/deferred
  // claim pins their owning plan through settlement.
  std::span<const std::shared_ptr<const PreparedDenseTransformerUnit>>
      evaluation_units;
  std::span<const ServingOperation> evaluation_operations;
  std::span<const TensorHandle> evaluation_outputs;
  // Generation consumes only the last row; complete-tensor execution keeps
  // the default full-row demand. Frozen with the physical member's bindings.
  bool sampling_row_only = false;
  bool preserve_draft_seed = false;
  // Device verification retains a compact U32 result per target row.
  TensorHandle draft_device_input;
  TensorHandle draft_seed_output;
  TensorHandle qwen4_pre_head_output;
  TensorHandle draft_feedback_output;
  TensorHandle draft_verification_output;
  std::size_t draft_verification_vocabulary = 0;
  std::vector<std::uint64_t> draft_verification_draws;
  // The coordinator optionally lends a stable conversion region for the
  // selected cohort. Retained commands carry the same reader lifetime.
  TensorHandle parallel_input_conversion_scratch;
  std::shared_ptr<DenseTransformerPleHandoff> ple_export;
#endif
};

struct DenseTransformerPhysicalExecutionContext {
  PhysicalGemmReadyBuckets &ready;
  CpuPhysicalBatcher *batcher = nullptr;
  std::uint64_t execution_model_identity = 0;
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_n_jobs = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  TransformerVulkanBackend *vulkan_backend = nullptr;
  std::shared_ptr<CpuAsyncExecutionRuntime> cpu_runtime;
#endif
  CpuTransformerGemmPolicy cpu_gemm_policy;
  // Empty retains the established whole-round provider choice. A selected
  // layer plan lets the common lowerer execute prepared CPU dense regions
  // without publishing a mixed service or changing the existing batch owner.
  std::span<const FixedWeightPlace> dense_layer_places;
#ifdef VULFORMER_ENABLE_VULKAN
  // The local service publishes cross-device activation at the completed
  // physical unit boundary. Suppress Q4.5's same-backend CPU-region copy.
  bool local_multi_device_boundaries = false;
  const LocalExecutableVulkanBackendGroup *local_backends = nullptr;
  // The coordinator could not grant this round's optional cyclic layer
  // resources; execute the already admitted ordinary physical route.
  bool cyclic_preclaim_refused = false;
  // Ordinary admission occurs only after compiled/cyclic selection. Refusal
  // returns the unchanged physical claim to its service owner, without GPU
  // execution or result publication. Direct lowerer callers may stay sync.
  void *ordinary_admission_context = nullptr;
  bool (*admit_ordinary_layer)(void *,
                              std::span<const ServingOperation>) = nullptr;
  // Whole-span selection acquires its own covering resources. Return unused
  // layer-only reservations first; a miss requires coordinator re-admission.
  bool (*release_layer_admission_for_span)(void *) = nullptr;
  bool ordinary_layer_resume = false;
  bool retained_layer_resume = false;
  // A private layer executor consumes its CPU attention before returning to
  // the target service instead of publishing a target-service continuation.
  bool inline_vulkan_attention = false;
  // A mixed queued/fresh group resumes only its unsubmitted ordinary subset.
  // The complete physical round remains the original publication owner.
  std::span<const ServingOperation> ordinary_resume_operations;
  // An admitted service claim retains this returned span/head completion.
  // Direct callers without an output keep their synchronous execution contract.
  TransformerVulkanLayerBatchCompletionAuthority *gpu_completion = nullptr;
#endif
};

struct DenseTransformerPhysicalObservation {
  // Count only groups whose exact physical or attention completion was
  // acknowledged by this round, never groups from the shared runtime.
  std::uint64_t m17_settled_groups = 0;
  std::uint64_t gemm_n_jobs = 0;
  std::uint64_t physical_publications = 0;
  std::uint64_t physical_claims = 0;
  std::uint64_t physical_multi_member_claims = 0;
  std::uint64_t physical_deliveries = 0;
  std::uint64_t physical_gemm_rows = 0;
  std::uint64_t suppressed_finalization_members = 0;
  std::uint64_t mixed_output_finalization_rounds = 0;
  std::uint64_t request_owned_prefill_layer_rows = 0;
  std::uint64_t ahead_prefill_host_bindings_prepared = 0;
  std::uint64_t cpu_routed_rows = 0;
  std::uint64_t attention_tiles = 0;
  std::uint64_t attention_reductions = 0;
  bool vulkan_attention_deferred = false;
  bool vulkan_ordinary_admission_pending = false;
};

// Advances independent future host bindings from the current submitted claim.
// Optional detailed PREF timestamps describe actual CPU preparation overlap.
void prepare_dense_transformer_ahead_inputs(
    std::span<const DenseTransformerPhysicalMember> members,
    DenseTransformerPhysicalObservation &observation);

void execute_dense_transformer_unit_round(
    CpuExecutionProducer *producer,
    std::atomic<std::uint64_t> &next_group_identity,
    std::span<const DenseTransformerPhysicalMember> members,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation,
    std::vector<DenseTransformerUnitResult> &results);

#ifdef VULFORMER_ENABLE_VULKAN
// Borrow the service's reserved result storage; request leases and settlement
// remain in the lifecycle owner while this lowerer owns physical continuation.
struct DenseTransformerPhysicalContinuation {
  std::span<const DenseTransformerPhysicalMember> members;
  std::span<const ProviderSubmissionIdentity> submissions;
  std::span<const ProviderReadyRoute> resume_routes;
  std::span<TransformerVulkanLayerResume> resume_dispositions;
  std::vector<DenseTransformerUnitResult> &results;
  std::vector<std::optional<std::int64_t>> &selected_tokens;
  std::vector<std::uint8_t> &aggregate_decode_completed;
};

// Complete a cyclic retained post through the same selected expert dispatcher
// and canonical ordered merge used by ordinary local physical rounds.
void complete_cyclic_local_gpu_routed_layer(
    TransformerVulkanBackend &backend,
    const LocalExecutableVulkanBackendGroup &backends,
    std::span<const DenseTransformerPhysicalMember> members,
    std::span<const ServingOperation> operations, std::size_t layer,
    DenseTransformerPhysicalExecutionContext *selected_cpu_context = nullptr,
    DenseTransformerPhysicalObservation *selected_cpu_observation = nullptr);

// Consume the already submitted post, then perform the existing ordered
// expert/PLE and result continuation. Service completion workers own this call.
void complete_dense_transformer_unit_round(
    TransformerVulkanBackend &backend,
    const std::shared_ptr<CpuAsyncExecutionRuntime> &runtime,
    std::atomic<std::uint64_t> &next_group_identity,
    DenseTransformerPhysicalContinuation resume,
    TransformerVulkanLayerBatchCompletionAuthority completion,
    DenseTransformerPhysicalExecutionContext *selected_cpu_context = nullptr,
    DenseTransformerPhysicalObservation *selected_cpu_observation = nullptr,
    const LocalExecutableVulkanBackendGroup *local_backends = nullptr);
#endif

} // namespace vulformer
