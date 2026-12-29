#pragma once

#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_model_package.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "kv/request_paged_kv_state.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stop_token>
#include <vector>

namespace vulformer {

#ifdef VULFORMER_ENABLE_VULKAN
class VulkanKvRequestReservation;
#endif

#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
#endif

struct Gemma4MoeM17Observations {
  std::uint64_t admitted_groups = 0;
  std::uint64_t completed_groups = 0;
  std::uint64_t acknowledged_groups = 0;
  std::uint64_t prepared_gemm_n_jobs = 0;
  std::uint64_t paged_attention_tiles = 0;
  std::uint64_t paged_attention_reductions = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t synchronous_legacy_fallbacks = 0;
};

struct Gemma4MoeExpertSelectionTrace {
  std::size_t logical_row = 0;
  std::size_t selected_slot = 0;
  std::size_t expert_id = 0;
  float selected_weight = 0.0f;
  std::vector<float> expert_input;
  std::vector<float> gate_projection;
  std::vector<float> up_projection;
  std::vector<float> activated_gate;
  std::vector<float> gated_product;
  std::vector<float> down_projection;
  std::vector<float> weighted_contribution;
};

struct Gemma4MoeExpertMembershipTrace {
  std::size_t logical_row = 0;
  std::size_t selected_slot = 0;
};

struct Gemma4MoeRoutingLayerTrace {
  std::size_t layer = 0;
  std::size_t rows = 0;
  std::vector<float> hybrid_input;
  std::vector<float> attention_result;
  std::vector<float> attention_post_norm;
  std::vector<float> moe_input;
  std::vector<float> attention_residual;
  std::vector<float> dense_pre_norm;
  std::vector<float> dense_gate;
  std::vector<float> dense_up;
  std::vector<float> dense_activated_gate;
  std::vector<float> dense_product;
  std::vector<float> dense_down;
  std::vector<float> dense_post_norm;
  std::vector<float> router_input;
  std::vector<float> router_norm;
  std::vector<float> router_scaled_input;
  std::vector<float> router_logits;
  std::vector<float> routing_probabilities;
  std::vector<std::size_t> selected_expert_ids;
  std::vector<float> selected_weights;
  std::vector<std::vector<Gemma4MoeExpertMembershipTrace>>
      per_expert_logical_rows;
  std::vector<Gemma4MoeExpertSelectionTrace> selections;
  std::vector<float> merged_moe_output;
  std::vector<float> moe_post_norm;
  std::vector<float> hybrid_post_norm;
  std::vector<float> ple_gate;
  std::vector<float> ple_product;
  std::vector<float> ple_projection;
  std::vector<float> ple_post_norm;
  std::vector<float> layer_output;
};

struct Gemma4MoeExecutionLimits {
  std::size_t provisional_float_capacity = 0;
  std::size_t gemm_root_capacity = 0;
  std::size_t attention_root_capacity = 0;
  std::size_t continuation_capacity = 0;
  std::size_t completion_capacity = 0;
  std::size_t group_capacity = 0;
  std::size_t producer_capacity = 0;
  std::size_t routed_row_capacity = 0;
  std::size_t expert_workspace_float_capacity = 0;
  std::size_t physical_workspace_float_capacity = 0;
  std::size_t routing_trace_float_capacity = 0;
  std::size_t conversion_scratch_float_capacity = 0;
};

struct Gemma4MoePhysicalRequirements {
  std::size_t provisional_float_capacity = 0;
  std::size_t maximum_gemm_roots = 0;
  std::size_t maximum_attention_roots = 0;
  std::size_t maximum_attention_summary_float_elements = 0;
  std::size_t external_root_capacity = 0;
  std::size_t continuation_capacity = 0;
  std::size_t completion_capacity = 0;
  std::size_t group_capacity = 0;
  std::size_t producer_capacity = 0;
  std::size_t routed_row_capacity = 0;
  std::size_t expert_workspace_float_capacity = 0;
  std::size_t physical_workspace_float_capacity = 0;
  std::size_t routing_trace_float_capacity = 0;
  std::size_t conversion_scratch_float_capacity = 0;
};

// Reports logical per-unit activation inventories independently of Float32-only
// attention, merge, and terminal-logit scratch. Physical storage demand is
// reported separately by the workspace plan, including shared layer slots.
struct Gemma4MoeActivationStorageObservation {
  ActivationStorageMode mode = ActivationStorageMode::Float32;
  std::size_t retained_activation_elements = 0;
  std::size_t retained_activation_bytes = 0;
  std::size_t conversion_scratch_float_elements = 0;
  std::size_t final_logit_float_elements = 0;
};

struct Gemma4MoeStepResult {
  std::vector<float> logits;
  std::vector<int> logical_positions;
  Gemma4MoeM17Observations observations;
  Gemma4MoeActivationStorageObservation activation_storage;
  std::vector<Gemma4MoeRoutingLayerTrace> routing_trace;
  bool publication_suppressed = false;
};

// Describes the two alternating layer slots and request-global tensors needed
// by one sequential Gemma 4 MoE step without retaining every layer workspace.
struct Gemma4MoeStepWorkspacePlan {
  std::size_t global_float_capacity = 0;
  std::size_t layer_slot_float_capacity = 0;
  std::size_t layer_slot_count = 0;
  std::size_t internal_float_capacity = 0;
  std::size_t result_float_capacity = 0;
  std::size_t provisional_float_capacity = 0;
  std::size_t global_byte_capacity = 0;
  std::size_t layer_slot_byte_capacity = 0;
  std::size_t conversion_scratch_float_capacity = 0;
};

// Derive the checked reusable host-workspace ceiling for one sequential step.
// Tasks are an explicit per-layer ceiling; the actual step uses each layer's
// task count. CPU-KV queries retain the conservative CPU embedding conversion
// ceiling; GPU-KV and actual GPU execution allocate no CPU embedding vectors.
Gemma4MoeStepWorkspacePlan plan_gemma4_moe_step_workspace(
    const Gemma4MoeResolvedConfig &config, std::size_t rows,
    std::size_t maximum_attention_tasks,
    ActivationStorageMode storage_mode = ActivationStorageMode::Float32,
    bool cpu_paged = true);

Gemma4MoePhysicalRequirements plan_r8_1_gemma4_moe_step(
    const Gemma4MoeModelPackage &model, const RequestPagedKvState &paged_kv,
    std::size_t token_count, std::size_t gemm_split_capacity);

struct Gemma4MoeTestAdmittedWorkGate {
  std::function<void()> entered;
  std::function<void()> wait_until_released;
  std::function<void()> before_admission_entered;
  std::function<void()> wait_before_admission_release;
};

class Gemma4MoeCancelledBeforeAdmission final : public std::runtime_error {
public:
  Gemma4MoeCancelledBeforeAdmission()
      : std::runtime_error("Gemma4Moe request cancelled before admission") {}
};

class ModelExecutionRequestRuntimeController;
class PreparedArchitectureSemanticProgram;

class PreparedGemma4MoeUnit {
public:
  virtual ~PreparedGemma4MoeUnit() = default;
  virtual const ModelExecutionTensorBinding &output() const noexcept = 0;
  virtual std::size_t unit_index() const noexcept = 0;
  virtual void
  validate_serving_operation(const ServingOperation &operation) const = 0;
};

struct Gemma4MoePhysicalMember {
  ServingOperation serving_operation;
  std::shared_ptr<const PreparedGemma4MoeUnit> prepared;
#ifdef VULFORMER_ENABLE_VULKAN
  bool gpu_greedy_selection = false;
  std::span<const std::shared_ptr<const PreparedGemma4MoeUnit>>
      evaluation_units;
  std::span<const ServingOperation> evaluation_operations;
  // Generation consumes only the last row; complete-tensor execution keeps
  // the default full-row demand. Frozen with the physical member's bindings.
  bool sampling_row_only = false;
#endif
};
#ifdef VULFORMER_ENABLE_VULKAN
// Resolves only family-owned attention semantics; common ticket composition
// retains the returned immutable view through covering completion.
std::optional<TransformerVulkanDecodeLayerView>
gemma4_moe_decode_layer_view(const Gemma4MoePhysicalMember &member,
                             std::size_t layer);
#endif

Gemma4MoePhysicalMember
make_gemma4_moe_physical_member(const ServingOperation &operation,
                                const PendingModelOperation &pending);

enum class Gemma4MoeExpertProjection { Gate, Up, Down };

struct Gemma4MoeExpertClaimMemberEvidence {
  ModelExecutionRequestId request_id;
  std::size_t packed_row_begin = 0;
  std::size_t packed_row_end = 0;
  std::size_t logical_m = 0;
};

struct Gemma4MoeTestExpertClaimCapture {
  bool enabled = false;
  std::size_t expert_id = 0;
  Gemma4MoeExpertProjection projection = Gemma4MoeExpertProjection::Gate;
  PhysicalGemmSemantic semantic = PhysicalGemmSemantic::FfnProjection;
  std::span<Gemma4MoeExpertClaimMemberEvidence> members;
  std::size_t captured_members = 0;
};

struct Gemma4MoePhysicalExecutionContext {
  PhysicalGemmReadyBuckets &ready;
  CpuPhysicalBatcher *batcher = nullptr;
  std::uint64_t model_package_identity = 0;
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_n_jobs = 0;
  Gemma4MoeTestAdmittedWorkGate test_work_gate;
  Gemma4MoeTestExpertClaimCapture *test_expert_claim_capture = nullptr;
#ifdef VULFORMER_ENABLE_VULKAN
  TransformerVulkanBackend *vulkan_backend = nullptr;
  std::shared_ptr<CpuAsyncExecutionRuntime> cpu_runtime;
#endif
};

struct Gemma4MoeUnitRoundMetrics {
  std::uint64_t admitted_groups = 0;
  std::uint64_t completed_groups = 0;
  std::uint64_t acknowledged_groups = 0;
  std::uint64_t gemm_n_jobs = 0;
  std::uint64_t physical_publications = 0;
  std::uint64_t physical_claims = 0;
  std::uint64_t physical_multi_member_claims = 0;
  std::uint64_t physical_deliveries = 0;
  std::uint64_t physical_gemm_rows = 0;
  std::uint64_t expert_routed_rows = 0;
  std::vector<std::uint64_t> expert_memberships;
  std::uint64_t expert_multi_request_claims = 0;
  std::uint64_t expert_different_m_claims = 0;
  std::uint64_t attention_tiles = 0;
  std::uint64_t attention_reductions = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  bool vulkan_attention_deferred = false;
#endif
};

struct Gemma4MoeRoutingTraceObserver {
  bool enabled = false;
  std::size_t float_capacity = 0;
};

class Gemma4MoeStepPlan {
public:
  Gemma4MoeStepPlan(
      std::shared_ptr<const Gemma4MoeModelPackage> model,
      std::shared_ptr<RequestPagedKvState> paged_kv,
      ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
      std::size_t tensor_arena_float_capacity,
      const Gemma4MoeRoutingTraceObserver &routing_observer = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<VulkanKvRequestReservation> gpu_reservation = {},
      std::shared_ptr<TransformerVulkanBackend> selected_backend = {}
#endif
      ,
      std::shared_ptr<const DenseTransformerExecutionModel> cpu_model =
          {});
  ~Gemma4MoeStepPlan();
  Gemma4MoeStepPlan(const Gemma4MoeStepPlan &) = delete;
  Gemma4MoeStepPlan &operator=(const Gemma4MoeStepPlan &) = delete;
  void begin_step();
  std::unique_ptr<ModelExecutionRequestRuntimeController>
  take_request_progression();
  const PreparedArchitectureSemanticProgram &semantic_program() const noexcept;
  std::span<const std::shared_ptr<const PreparedGemma4MoeUnit>>
  prepared_units() const noexcept;
  void validate_commit_preflight() const;
  void commit_prevalidated() noexcept;
  std::span<const int> logical_positions() const noexcept;
  const Gemma4MoeActivationStorageObservation &
  activation_storage_observation() const noexcept;
  std::vector<Gemma4MoeRoutingLayerTrace> take_routing_trace();

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void execute_gemma4_moe_unit_round(
    CpuExecutionProducer *producer,
    std::atomic<std::uint64_t> &next_group_identity,
    std::span<const Gemma4MoePhysicalMember> members,
    Gemma4MoePhysicalExecutionContext &physical_context,
    Gemma4MoeUnitRoundMetrics &metrics,
    std::vector<Gemma4MoeUnitResult> &results);

#ifdef VULFORMER_ENABLE_VULKAN
struct Gemma4MoePhysicalContinuation {
  std::span<const Gemma4MoePhysicalMember> members;
  std::span<const ProviderSubmissionIdentity> submissions;
  std::span<const ProviderReadyRoute> resume_routes;
  std::span<TransformerVulkanLayerResume> resume_dispositions;
  std::vector<Gemma4MoeUnitResult> &results;
  std::vector<ServingOperation> &completed_operations;
  std::vector<std::uint8_t> &completed_members;
};

void resume_gemma4_moe_unit_round(
    TransformerVulkanBackend &backend,
    const std::shared_ptr<CpuAsyncExecutionRuntime> &runtime,
    std::atomic<std::uint64_t> &next_group_identity, std::size_t ple_width,
    Gemma4MoePhysicalContinuation resume);
#endif

using Gemma4MoeStageHook =
    std::function<void(std::size_t layer, const char *stage)>;
using Gemma4MoeCancellationCheck = std::function<bool()>;

} // namespace vulformer
