#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_attention_coroutine.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_semantic_program.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/physical_operation/provider_progress.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace vulformer {

namespace gpt_oss_detail {
struct PreparedPhysicalProjection;
class LayerPlan;
} // namespace gpt_oss_detail

class CpuAsyncExecutionRuntime;
class CpuExecutionProducer;
class CpuPhysicalBatcher;
class PhysicalGemmReadyBuckets;
struct VulkanExpertSelectedRow;
class GptOssPhysicalBatchCoordinator;
class GptOssPhysicalPreparedBarrier;
class GptOssPhysicalBatchLaunchStorage;
class GptOssPhysicalRunnableGeneration;
struct GptOssPhysicalParticipantRunnable {
  void *generation = nullptr;
  std::size_t participant = 0;
};
// The physical owner borrows a publication capability; E07 owns the actual
// bounded queue and lease, so no lower physical object depends on E07.
struct GptOssPhysicalParticipantPublisher {
  void *context = nullptr;
  void (*publish_authorized)(void *, GptOssPhysicalParticipantRunnable) noexcept =
      nullptr;
};
void execute_gpt_oss_physical_participant(
    GptOssPhysicalParticipantRunnable claim) noexcept;
void complete_gpt_oss_physical_participant(
    GptOssPhysicalParticipantRunnable claim) noexcept;
class GptOssPhysicalMembershipTestAccess;
class GptOssTransactionCompletionTestAccess;
class GptOssBorrowedTransactionProgression;
struct GptOssPhysicalBatchLaunchTestHook;
struct GptOssPhysicalBatchCoordinatorSnapshot;
class GptOssRequestTransaction;
struct GptOssRequestPhysicalCapability;
#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
class GptOssVulkanExpertBatchCoordinator;
#endif

// Construction-only physical capacity authority.  A request transaction uses
// this view to prepare immutable claims, but never retains it.
struct GptOssTransactionPreparationContext {
  CpuAsyncExecutionRuntime &runtime;
  PhysicalGemmReadyBuckets &physical_ready;
  CpuPhysicalBatcher &physical_batcher;
  PhysicalGemmCandidateLimits physical_limits;
  // A committed prefix may still belong to the prompt; it is not decode.
  bool continuing_prefill = false;
#ifdef VULFORMER_ENABLE_VULKAN
  // Pins the request's GPU page authority through semantic preparation.
  std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
#endif
};

// A call-scoped service capability for the stable scheduler/provider owners.
// Its synchronization authorities are private, and the transaction cannot
// retain this object across provider suspension.
class GptOssServiceExecutionCapability {
public:
  GptOssServiceExecutionCapability(
      CpuAsyncExecutionRuntime &runtime, CpuExecutionProducer &producer,
      ServingSchedulerCore &scheduler, PhysicalGemmReadyBuckets &physical_ready,
      CpuPhysicalBatcher &physical_batcher, std::mutex &scheduler_mutex,
      std::mutex &producer_mutex
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      TransformerVulkanBackend *vulkan_backend,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime
#endif
      ) noexcept;
  GptOssServiceExecutionCapability(const GptOssServiceExecutionCapability &) =
      delete;
  GptOssServiceExecutionCapability &
  operator=(const GptOssServiceExecutionCapability &) = delete;
  GptOssServiceExecutionCapability(GptOssServiceExecutionCapability &&) =
      delete;
  GptOssServiceExecutionCapability &
  operator=(GptOssServiceExecutionCapability &&) = delete;
  CpuAsyncExecutionRuntime &runtime() const noexcept;
  CpuExecutionProducer &producer() const noexcept;
  ServingSchedulerCore &scheduler() const noexcept;
  PhysicalGemmReadyBuckets &physical_ready() const noexcept;
  CpuPhysicalBatcher &physical_batcher() const noexcept;
  std::unique_lock<std::mutex> lock_scheduler() const;
  std::unique_lock<std::mutex> lock_producer() const;
#ifdef VULFORMER_ENABLE_VULKAN
  TransformerVulkanBackend *vulkan_backend() const noexcept;
  const std::shared_ptr<CpuAsyncExecutionRuntime> &
  shared_cpu_runtime() const noexcept;
#endif

private:
  CpuAsyncExecutionRuntime &runtime_;
  CpuExecutionProducer &producer_;
  ServingSchedulerCore &scheduler_;
  PhysicalGemmReadyBuckets &physical_ready_;
  CpuPhysicalBatcher &physical_batcher_;
  std::mutex &scheduler_mutex_;
  std::mutex &producer_mutex_;
#ifdef VULFORMER_ENABLE_VULKAN
  TransformerVulkanBackend *vulkan_backend_;
  std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime_;
#endif
};

// A one-shot RAII membership in one transient service execution cohort.  The
// request transaction receives it only while advancing; destruction retires
// the exact CPU/Vulkan slots before suspension can retain the transaction.
class GptOssPhysicalExecutionMembership {
public:
  GptOssPhysicalExecutionMembership() noexcept = default;
  ~GptOssPhysicalExecutionMembership();
  GptOssPhysicalExecutionMembership(const GptOssPhysicalExecutionMembership &) =
      delete;
  GptOssPhysicalExecutionMembership &
  operator=(const GptOssPhysicalExecutionMembership &) = delete;
  GptOssPhysicalExecutionMembership(
      GptOssPhysicalExecutionMembership &&other) noexcept
      : cpu_(std::exchange(other.cpu_, nullptr)),
        participant_(std::exchange(other.participant_, 0)),
        cpu_identity_(std::exchange(other.cpu_identity_, 0))
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        vulkan_(std::exchange(other.vulkan_, nullptr)),
        vulkan_identity_(std::exchange(other.vulkan_identity_, 0))
#endif
  {
  }
  GptOssPhysicalExecutionMembership &
  operator=(GptOssPhysicalExecutionMembership &&) = delete;

  GptOssPhysicalBatchCoordinator *cpu() const noexcept { return cpu_; }
  std::size_t participant() const noexcept { return participant_; }
  std::uint64_t cpu_identity() const noexcept { return cpu_identity_; }
#ifdef VULFORMER_ENABLE_VULKAN
  GptOssVulkanExpertBatchCoordinator *vulkan() const noexcept {
    return vulkan_;
  }
  std::uint64_t vulkan_identity() const noexcept { return vulkan_identity_; }
#endif

private:
  friend class GptOssPhysicalBatchParticipation;
  friend class GptOssPhysicalMembershipTestAccess;
  GptOssPhysicalExecutionMembership(GptOssPhysicalBatchCoordinator *cpu,
                                    std::size_t participant
#ifdef VULFORMER_ENABLE_VULKAN
                                    ,
                                    GptOssVulkanExpertBatchCoordinator *vulkan
#endif
                                    ) noexcept
      : cpu_(cpu), participant_(participant)
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        vulkan_(vulkan)
#endif
  {
  }
  GptOssPhysicalBatchCoordinator *cpu_ = nullptr;
  std::size_t participant_ = 0;
  std::uint64_t cpu_identity_ = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  GptOssVulkanExpertBatchCoordinator *vulkan_ = nullptr;
  std::uint64_t vulkan_identity_ = 0;
#endif
};

// One move-only participation authority issued by the physical rendezvous
// owner.  It exposes only the prepared-claim limit, preparation rendezvous,
// and a single consuming checkout of the execution membership.
class GptOssPhysicalBatchParticipation {
public:
  GptOssPhysicalBatchParticipation() noexcept = default;
  ~GptOssPhysicalBatchParticipation();
  GptOssPhysicalBatchParticipation(const GptOssPhysicalBatchParticipation &) =
      delete;
  GptOssPhysicalBatchParticipation &
  operator=(const GptOssPhysicalBatchParticipation &) = delete;
  GptOssPhysicalBatchParticipation(
      GptOssPhysicalBatchParticipation &&other) noexcept
      : cpu_(std::exchange(other.cpu_, nullptr)),
        participant_(std::exchange(other.participant_, 0)),
        barrier_(std::exchange(other.barrier_, nullptr)),
        prepared_synchronized_(
            std::exchange(other.prepared_synchronized_, false)),
        membership_available_(std::exchange(other.membership_available_, false))
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        vulkan_(std::exchange(other.vulkan_, nullptr))
#endif
  {
  }
  GptOssPhysicalBatchParticipation &
  operator=(GptOssPhysicalBatchParticipation &&) = delete;

  PhysicalGemmCandidateLimits
  candidate_limits(PhysicalGemmCandidateLimits single_request) const noexcept;
  void synchronize_prepared() noexcept;
  GptOssPhysicalExecutionMembership take_membership() noexcept;

private:
  friend class GptOssPhysicalMembershipTestAccess;
  friend class GptOssPhysicalRunnableGeneration;
  GptOssPhysicalBatchParticipation(GptOssPhysicalBatchCoordinator *cpu,
                                   std::size_t participant,
                                   GptOssPhysicalPreparedBarrier *barrier
#ifdef VULFORMER_ENABLE_VULKAN
                                   ,
                                   GptOssVulkanExpertBatchCoordinator *vulkan
#endif
                                   ) noexcept;

  GptOssPhysicalBatchCoordinator *cpu_ = nullptr;
  std::size_t participant_ = 0;
  GptOssPhysicalPreparedBarrier *barrier_ = nullptr;
  bool prepared_synchronized_ = false;
  bool membership_available_ = true;
#ifdef VULFORMER_ENABLE_VULKAN
  GptOssVulkanExpertBatchCoordinator *vulkan_ = nullptr;
#endif
};

class GptOssPhysicalBatchParticipant {
public:
  virtual ~GptOssPhysicalBatchParticipant() = default;
  virtual void execute(GptOssPhysicalBatchParticipation participation) = 0;
};

struct GptOssPhysicalBatchLaunchTestHook {
  std::function<void(std::size_t participant)> before_participant_publication;
  // Holds the completion gate after zero is published, before reclamation.
  std::function<void(std::mutex &)> after_final_completion_publication;
};

struct GptOssCompleteLayerWorkspace {
  ModelExecutionTensorBinding input_norm;
  CpuFloat32GptOssSlidingAttentionWorkspace attention;
  ModelExecutionTensorBinding attention_output, attention_residual,
      post_attention_norm;
  CpuFloat32RoutedExpertsWorkspace routed;
  ModelExecutionTensorBinding routed_output, output;
};

struct GptOssCompleteRequestTensors {
  ModelExecutionTensorBinding embedding_output;
  std::vector<GptOssCompleteLayerWorkspace> layers;
  ModelExecutionTensorBinding final_norm, logits;
};

GptOssCompleteRequestTensors
make_gpt_oss_complete_request_tensors(std::size_t rows,
                                      std::size_t committed_tokens);
GptOssCompleteRequestTensors make_gpt_oss_complete_request_tensors(
    const GptOssResolvedConfig &config, std::size_t rows,
    std::size_t committed_tokens,
    ActivationStorageMode storage_mode = ActivationStorageMode::Float32);

struct GptOssM17CompleteRequirements {
  std::size_t request_tensor_float_capacity = 0;
  std::size_t terminal_logit_float_capacity = 0;
  std::size_t scheduler_request_capacity = 0;
  std::size_t scheduler_job_capacity = 0;
  std::size_t scheduler_unit_capacity = 0;
  std::size_t scheduler_operation_capacity = 0;
  std::size_t scheduler_ready_capacity = 0;
  std::size_t scheduler_completion_capacity = 0;
  std::size_t attention_root_capacity = 0;
  std::size_t continuation_capacity = 0;
  std::size_t routed_selection_capacity = 0;
  std::size_t physical_packed_row_capacity = 0;
  std::size_t physical_workspace_float_capacity = 0;
  std::size_t kv_page_capacity = 0;
  std::size_t kv_slot_capacity = 0;
  std::size_t group_capacity = 0;
  std::size_t completion_capacity = 0;
  std::size_t producer_capacity = 0;
  std::size_t worker_capacity = 0;
};

using GptOssM17CompleteLimits = GptOssM17CompleteRequirements;

GptOssM17CompleteRequirements
plan_gpt_oss_m17_complete_model(const RequestPagedKvState &paged_kv,
                                const GptOssCompleteRequestTensors &tensors,
                                std::size_t rows);
GptOssM17CompleteRequirements plan_gpt_oss_m17_complete_model(
    const GptOssResolvedConfig &config, const RequestPagedKvState &paged_kv,
    const GptOssCompleteRequestTensors &tensors, std::size_t rows);

struct GptOssM17RequestPeakRequirements {
  GptOssM17CompleteRequirements step;
  std::size_t provisional_float_capacity = 0;
};

// Plan the largest reachable physical prefill/decode step before service
// publication, without constructing tensor storage for every future step.
GptOssM17RequestPeakRequirements plan_gpt_oss_m17_request_peak(
    const GptOssResolvedConfig &config, const RequestPagedKvConfig &kv,
    ActivationStorageMode storage_mode, std::size_t prompt_tokens,
    std::size_t generation_tokens, std::size_t prefill_chunk_tokens);

struct GptOssCompleteModelExecutionResult;
using GptOssCompleteCancellationCheck =
    std::function<bool(std::size_t next_unit_index)>;
using GptOssCompleteAdmittedHook = std::function<void()>;
struct GptOssM17PlanTestWorkGate {
  std::function<void()> after_prepare_step;
};
enum class GptOssM17SettlementStage {
  Attention,
  AttentionPhysical,
  RoutedPhysical,
  TerminalPhysical,
  BeforeFinalization,
};
using GptOssM17BeforeSettlementHook =
    std::function<void(GptOssM17SettlementStage, std::size_t unit_index)>;

struct GptOssCompleteModelExecutionResult {
  TensorHandle logits;
  // A completed resident program publishes its argmax without a logit readback.
  std::optional<std::int64_t> device_selected_token;
  std::vector<OperationKind> publications;
  std::size_t scheduler_units = 0;
  std::size_t admitted_groups = 0;
  std::size_t completed_groups = 0;
  std::size_t acknowledged_groups = 0;
  std::size_t physical_claims = 0;
  std::size_t attention_groups = 0;
  std::size_t attention_tiles = 0;
  std::size_t attention_reductions = 0;
  ServingJobKind scheduler_job_kind = ServingJobKind::PrefillChunk;
  int scheduler_logical_token_begin = 0;
  int scheduler_token_count = 0;
  int scheduler_required_kv_tokens = 0;
  bool publication_suppressed = false;
  bool authority_drained = false;
};

#ifdef VULFORMER_ENABLE_VULKAN
using GptOssBorrowedExecutionOutcome =
    std::variant<GptOssCompleteModelExecutionResult, ProviderPendingOperation>;

// One already-selected physical member, retaining its transaction across the
// ordinary E06 suspension. This is cold compilation input, not a new lifecycle.
struct GptOssCompiledCohortMember {
  std::shared_ptr<GptOssRequestTransaction> transaction;
  std::optional<ProviderOperationResumption> resumption;
};

// Adopts the common complete decode program for a compatible one-row cohort.
// A declined cold probe preserves the transaction for ordinary progression.
std::optional<std::vector<GptOssBorrowedExecutionOutcome>>
advance_gpt_oss_compiled_cohort(
    std::span<const GptOssCompiledCohortMember> members,
    GptOssServiceExecutionCapability &capability);


GptOssBorrowedExecutionOutcome advance_gpt_oss_borrowed_execution(
    const std::shared_ptr<GptOssRequestTransaction> &transaction,
    GptOssServiceExecutionCapability &capability,
    GptOssPhysicalExecutionMembership membership,
    std::optional<ProviderOperationResumption> resumption,
    const GptOssCompleteCancellationCheck &cancellation_requested = {},
    const GptOssCompleteAdmittedHook &after_begin_step = {},
    const GptOssM17BeforeSettlementHook &before_settlement = {});
#else
GptOssCompleteModelExecutionResult execute_gpt_oss_request_transaction(
    const std::shared_ptr<GptOssRequestTransaction> &transaction,
    GptOssServiceExecutionCapability &capability,
    GptOssPhysicalExecutionMembership membership,
    const GptOssCompleteCancellationCheck &cancellation_requested = {},
    const GptOssCompleteAdmittedHook &after_begin_step = {},
    const GptOssM17BeforeSettlementHook &before_settlement = {});
#endif

struct GptOssPhysicalBatchCoordinatorSnapshot {
  std::size_t physical_claims = 0;
  std::size_t physical_members = 0;
  std::size_t multi_member_claims = 0;
  std::size_t maximum_claim_members = 0;
  std::size_t maximum_packed_rows = 0;
};

// Fixed descriptor-owned rendezvous storage reserves all first-party launch
// state before a physical cohort can be authorized.
class GptOssPhysicalBatchLaunchStorage {
public:
  GptOssPhysicalBatchLaunchStorage(std::size_t maximum_participants
#ifdef VULFORMER_ENABLE_VULKAN
                                   ,
                                   TransformerVulkanBackend *vulkan_backend
#endif
  );
  ~GptOssPhysicalBatchLaunchStorage();
  GptOssPhysicalBatchLaunchStorage(const GptOssPhysicalBatchLaunchStorage &) =
      delete;
  GptOssPhysicalBatchLaunchStorage &
  operator=(const GptOssPhysicalBatchLaunchStorage &) = delete;

private:
  friend GptOssPhysicalBatchCoordinatorSnapshot
  run_prepared_gpt_oss_physical_batch(
      GptOssPhysicalBatchLaunchStorage &,
      GptOssPhysicalParticipantPublisher,
      PhysicalGemmReadyBuckets &,
      CpuPhysicalBatcher &, std::size_t,
      std::span<class GptOssPhysicalBatchParticipant *>
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      TransformerVulkanBackend *
#endif
      ,
      const std::function<void()> &, const GptOssPhysicalBatchLaunchTestHook &);
  class Impl;
  std::unique_ptr<Impl> impl_;
};

class GptOssPhysicalBatchCoordinator {
public:
  explicit GptOssPhysicalBatchCoordinator(std::size_t maximum_participants);
  GptOssPhysicalBatchCoordinator(PhysicalGemmReadyBuckets &ready,
                                 CpuPhysicalBatcher &batcher,
                                 std::size_t participants,
                                 std::size_t maximum_packed_rows);
  ~GptOssPhysicalBatchCoordinator();
  GptOssPhysicalBatchCoordinator(const GptOssPhysicalBatchCoordinator &) =
      delete;
  GptOssPhysicalBatchCoordinator &
  operator=(const GptOssPhysicalBatchCoordinator &) = delete;
  // Rebind fixed storage to one exact cohort without growing heap capacity.
  void reset(PhysicalGemmReadyBuckets &ready, CpuPhysicalBatcher &batcher,
             std::size_t participants, std::size_t maximum_packed_rows);
  GptOssPhysicalBatchCoordinatorSnapshot snapshot() const noexcept;

private:
  friend class GptOssPhysicalBatchParticipation;
  friend class GptOssPhysicalExecutionMembership;
  friend class GptOssPhysicalMembershipTestAccess;
  friend class GptOssBorrowedTransactionProgression;
  friend class GptOssMultiRequestService;
  friend class GptOssRequestTransaction;
  friend GptOssCompleteModelExecutionResult execute_gpt_oss_request_transaction(
      const std::shared_ptr<GptOssRequestTransaction> &transaction,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement);
#ifdef VULFORMER_ENABLE_VULKAN
  friend GptOssBorrowedExecutionOutcome advance_gpt_oss_borrowed_execution(
      const std::shared_ptr<GptOssRequestTransaction> &transaction,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
      std::optional<ProviderOperationResumption> resumption,
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement);
#endif
  std::uint64_t membership_identity() const noexcept;
  void drop_participant(std::size_t participant,
                        std::uint64_t identity) noexcept;
  PhysicalGemmCandidateLimits candidate_limits() const noexcept;
  void arrive(std::size_t participant, std::uint64_t identity,
              std::optional<PhysicalGemmOperation> operation,
              gpt_oss_detail::PreparedPhysicalProjection *prepared,
              GptOssCompleteModelExecutionResult &result,
              GptOssM17SettlementStage stage,
              const GptOssM17BeforeSettlementHook &before_settlement,
              std::size_t unit) noexcept;
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Publish one exact cohort to the already-registered M17 participant source;
// the boundary hook runs before any member can become executable.
GptOssPhysicalBatchCoordinatorSnapshot run_prepared_gpt_oss_physical_batch(
    GptOssPhysicalBatchLaunchStorage &launch_storage,
    GptOssPhysicalParticipantPublisher publisher,
    PhysicalGemmReadyBuckets &ready, CpuPhysicalBatcher &batcher,
    std::size_t maximum_packed_rows,
    std::span<GptOssPhysicalBatchParticipant *> participants
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    TransformerVulkanBackend *vulkan_backend
#endif
    ,
    const std::function<void()> &before_participant_launch,
    const GptOssPhysicalBatchLaunchTestHook &launch_test_hook = {});

#ifdef VULFORMER_ENABLE_VULKAN
// A transient rendezvous for the members that the existing serving scheduler
// already selected for one Vulkan continuation round.  It owns neither a
// queue nor a worker and delegates the actual physical claim/submission to the
// common Vulkan backend.
class GptOssVulkanExpertBatchCoordinator {
public:
  GptOssVulkanExpertBatchCoordinator(TransformerVulkanBackend &backend,
                                     std::size_t participants);
  ~GptOssVulkanExpertBatchCoordinator();
  GptOssVulkanExpertBatchCoordinator(
      const GptOssVulkanExpertBatchCoordinator &) = delete;
  GptOssVulkanExpertBatchCoordinator &
  operator=(const GptOssVulkanExpertBatchCoordinator &) = delete;
  // Rebind fixed storage to the exact active membership for one launch.
  void reset(std::size_t participants);

private:
  friend class GptOssMultiRequestService;
  friend class GptOssPhysicalBatchParticipation;
  friend class GptOssPhysicalExecutionMembership;
  friend class GptOssPhysicalMembershipTestAccess;
  friend class GptOssBorrowedTransactionProgression;
  friend GptOssCompleteModelExecutionResult execute_gpt_oss_request_transaction(
      const std::shared_ptr<GptOssRequestTransaction> &transaction,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement);
  friend GptOssBorrowedExecutionOutcome advance_gpt_oss_borrowed_execution(
      const std::shared_ptr<GptOssRequestTransaction> &transaction,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
      std::optional<ProviderOperationResumption> resumption,
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement);
  std::uint64_t membership_identity() const noexcept;
  void drop_participant(std::size_t participant,
                        std::uint64_t identity) noexcept;
  void arrive_packed(std::size_t participant, std::uint64_t identity,
                     const ServingOperation &operation, std::size_t layer,
                     gpt_oss_detail::LayerPlan &plan,
                     std::span<const VulkanExpertSelectedRow> row_map,
                     const GptOssModelPackage &model) noexcept;
  void arrive_float(std::size_t participant, std::uint64_t identity,
                    const ServingOperation &operation,
                    std::size_t layer) noexcept;
  class Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

class GptOssTransactionCompletionProof {
public:
  GptOssTransactionCompletionProof(const GptOssTransactionCompletionProof &) =
      delete;
  GptOssTransactionCompletionProof &
  operator=(const GptOssTransactionCompletionProof &) = delete;
  GptOssTransactionCompletionProof(
      GptOssTransactionCompletionProof &&other) noexcept
      : owner_(std::exchange(other.owner_, nullptr)) {}
  GptOssTransactionCompletionProof &
  operator=(GptOssTransactionCompletionProof &&) = delete;

private:
  friend class GptOssRequestTransaction;
  friend class GptOssTransactionCompletionTestAccess;
  explicit GptOssTransactionCompletionProof(
      GptOssRequestTransaction *owner) noexcept
      : owner_(owner) {}
  GptOssRequestTransaction *owner_ = nullptr;
};

class GptOssRequestTransaction {
public:
  GptOssRequestTransaction(std::shared_ptr<const GptOssModelPackage> model,
                           std::shared_ptr<RequestPagedKvState> paged_kv,
                           std::vector<std::int64_t> token_ids,
                           GptOssCompleteRequestTensors tensors,
                           GptOssTransactionPreparationContext context,
                           GptOssM17CompleteLimits limits,
                           std::vector<int> logical_to_physical = {0, 1, 2, 3,
                                                                   4, 5, 6, 7},
                           GptOssM17PlanTestWorkGate test_work_gate = {});
  ~GptOssRequestTransaction();
  GptOssRequestTransaction(const GptOssRequestTransaction &) = delete;
  GptOssRequestTransaction &
  operator=(const GptOssRequestTransaction &) = delete;
  GptOssRequestTransaction(GptOssRequestTransaction &&) = delete;
  GptOssRequestTransaction &operator=(GptOssRequestTransaction &&) = delete;

  const TensorHandle &terminal_logits() const noexcept;
  std::span<const std::int32_t> layer_selected_experts(std::size_t layer) const;
  const TensorHandle &layer_selected_weights(std::size_t layer) const;
  const TensorHandle &layer_gate_up(std::size_t layer) const;
  const TensorHandle &layer_activated_gate(std::size_t layer) const;
  const TensorHandle &layer_gated_product(std::size_t layer) const;
  const TensorHandle &layer_expert_output(std::size_t layer) const;
  const TensorHandle &layer_weighted_output(std::size_t layer) const;
  const TensorHandle &layer_routed_output(std::size_t layer) const;
  const TensorHandle &layer_output(std::size_t layer) const;
  const TensorHandle &final_normalized_activation() const noexcept;
  std::span<const int> cache_positions() const noexcept;
  GptOssSemanticRepresentation semantic_representation() const noexcept;
  const GptOssSemanticModelPolicy &semantic_model_policy() const noexcept;
  std::span<const GptOssSemanticLayerPolicy> semantic_layers() const noexcept;
  std::span<const int> semantic_expert_mapping() const noexcept;
  std::size_t rows() const noexcept;
  // Verify that one provider-facing scheduler operation is the transaction's
  // exact currently suspended E02 operation.
  bool
  matches_current_operation(const ServingOperation &operation) const noexcept;

private:
  friend class GptOssMultiRequestService;
  friend class GptOssBorrowedTransactionProgression;
  GptOssRequestPhysicalCapability physical_capability() noexcept;
  // Bind every still-unconsumed projection claim to one exact cohort.
  void bind_physical_cohort_limits(PhysicalGemmReadyBuckets &,
                                   PhysicalGemmCandidateLimits);
  bool physical_execution_active() const noexcept;
  bool transaction_settled() const noexcept;
  // Materialize the stable first operation of every prepared semantic unit
  // before scheduler IDs are reserved for the complete physical evaluation.
  std::vector<PendingModelOperation> prepare_physical_operations();
  void begin_physical_candidate();
  std::size_t next_physical_unit() const noexcept;
  PendingModelOperation begin_physical_unit(std::size_t unit_index);
  std::optional<GptOssTransactionCompletionProof>
  complete_physical_unit(std::size_t unit_index,
                         const TensorHandle &unit_output);
  void settle_completed(GptOssTransactionCompletionProof proof);
  void cancel_physical_execution() noexcept;
  friend class GptOssTransactionCompletionTestAccess;
  friend GptOssCompleteModelExecutionResult execute_gpt_oss_request_transaction(
      const std::shared_ptr<GptOssRequestTransaction> &transaction,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement);
#ifdef VULFORMER_ENABLE_VULKAN
  friend GptOssBorrowedExecutionOutcome advance_gpt_oss_borrowed_execution(
      const std::shared_ptr<GptOssRequestTransaction> &transaction,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
      std::optional<ProviderOperationResumption> resumption,
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement);
#endif
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void merge_gpt_oss_weighted_experts_logical_order(
    std::span<const int> logical_experts, std::span<const float> weighted,
    std::span<float> merged, std::size_t rows, std::size_t top_k,
    std::size_t hidden_width, std::size_t expert_count) noexcept;

} // namespace vulformer
