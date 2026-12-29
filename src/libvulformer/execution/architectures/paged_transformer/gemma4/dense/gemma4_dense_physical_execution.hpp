#pragma once

#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_m17_operation_runnables.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/physical_operation/provider_readiness.hpp"
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class Gemma4DensePhysicalExecutor;

// One resolved CPU row/workspace inventory shared by native admission and
// the physical executor that allocates its retained GEMM banks.
struct Gemma4DenseCpuPhysicalWorkspacePlan {
  std::size_t provisional_float_elements = 0;
  std::size_t maximum_input_width = 0;
  std::size_t maximum_output_width = 0;

  CpuPhysicalBatcherConfig batcher_config(std::size_t members, std::size_t rows,
                                          std::size_t jobs) const noexcept {
    return {members, rows, maximum_input_width, maximum_output_width, jobs};
  }
};

Gemma4DenseCpuPhysicalWorkspacePlan plan_gemma4_dense_cpu_physical_workspace(
    const Gemma4DenseResolvedConfig &config);

class Gemma4DensePhysicalObservationAssociation {
public:
  Gemma4DensePhysicalObservationAssociation() = default;
  bool
  operator==(const Gemma4DensePhysicalObservationAssociation &) const = default;

private:
  friend class Gemma4DensePhysicalExecutor;
  Gemma4DensePhysicalObservationAssociation(
      const Gemma4DensePhysicalExecutor *executor,
      std::uint64_t round_identity) noexcept
      : executor_(executor), round_identity_(round_identity) {}

  const Gemma4DensePhysicalExecutor *executor_ = nullptr;
  std::uint64_t round_identity_ = 0;
};

struct Gemma4DensePhysicalExecutionLimits {
  std::size_t max_batch_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_shared_workspace_bytes = 0;
  std::size_t max_gemm_roots = 0;
  std::size_t max_provisional_bytes = 0;

  void validate(bool cpu_math = true) const;
};

struct Gemma4DensePhysicalMember {
  ServingDeviceRoundMember serving;
  PendingModelOperation pending;
#ifdef VULFORMER_ENABLE_VULKAN
  bool gpu_greedy_selection = false;
  bool defer_ple_conditioning = false;
  std::optional<ServingOperation> deferred_ple_conditioning_operation;
  std::optional<std::int64_t> deferred_ple_conditioning_token;
  std::span<const TransformerVulkanDecodeLayerView> evaluation_layers;
  std::span<const ServingOperation> evaluation_operations;
  const ModelExecutionTensorBinding *evaluation_final_output = nullptr;
  // Generation consumes only the last row; complete-tensor execution keeps
  // the default full-row demand. Frozen with the physical member's bindings.
  bool sampling_row_only = false;
#endif
};

struct Gemma4DensePhysicalObservationScalars {
  std::uint64_t provider_publications = 0;
  std::uint64_t provider_claims = 0;
  std::uint64_t provider_multi_member_claims = 0;
  std::uint64_t provider_deliveries = 0;
  std::uint64_t provider_backpressure_retries = 0;
  std::uint64_t submissions = 0;
  std::uint64_t completions = 0;
  std::uint64_t attention_operations = 0;
  std::uint64_t ffn_operations = 0;
  std::uint64_t ple_operations = 0;
  std::uint64_t ple_conditioning_operations = 0;
  std::uint64_t finalization_operations = 0;
  std::uint64_t gemm_n_jobs = 0;
  std::uint64_t attention_tiles = 0;
  std::uint64_t attention_reductions = 0;
  std::uint64_t packed_gemm_batches = 0;
  std::uint64_t packed_gemm_members = 0;
  std::uint64_t packed_gemm_rows = 0;
  std::uint64_t packed_attention_query = 0;
  std::uint64_t packed_attention_key = 0;
  std::uint64_t packed_attention_value = 0;
  std::uint64_t packed_attention_output = 0;
  std::uint64_t packed_ffn_gate = 0;
  std::uint64_t packed_ffn_up = 0;
  std::uint64_t packed_ffn_down = 0;
  std::uint64_t packed_ple_gate = 0;
  std::uint64_t packed_ple_projection = 0;
  std::uint64_t packed_conditioning_projection = 0;
  std::uint64_t packed_lm_head = 0;
  std::uint64_t packed_embedding_batches = 0;
  std::uint64_t packed_embedding_members = 0;
  std::uint64_t packed_embedding_rows = 0;
  std::uint64_t multi_member_batches = 0;
  std::uint64_t physical_packed_invocations = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  std::uint64_t vulkan_selector_rounds = 0;
  std::uint64_t vulkan_selector_multi_member_rounds = 0;
  std::uint64_t committed_page_h2d_operations = 0;
  std::uint64_t committed_page_h2d_bytes = 0;
#endif

  bool
  operator==(const Gemma4DensePhysicalObservationScalars &) const = default;
};

struct Gemma4DensePhysicalObservation
    : public Gemma4DensePhysicalObservationScalars {

private:
  friend class Gemma4DensePhysicalExecutor;
  void bind(Gemma4DensePhysicalObservationAssociation association) noexcept;
  bool validates(
      Gemma4DensePhysicalObservationAssociation association) const noexcept;

  Gemma4DensePhysicalObservationAssociation association_;
  Gemma4DensePhysicalObservationScalars bound_scalars_;
};

struct Gemma4DensePhysicalEmbeddingObservation {
  ServingDeviceRoundMember member;
  // This view is valid only while its owning round result retains the fixed
  // embedding_output_rows storage.
  std::span<const float> output_rows;
};

struct Gemma4DensePhysicalRoundResult {
  Gemma4DensePhysicalRoundResult() = default;
  Gemma4DensePhysicalRoundResult(const Gemma4DensePhysicalRoundResult &) =
      delete;
  Gemma4DensePhysicalRoundResult &
  operator=(const Gemma4DensePhysicalRoundResult &) = delete;
  Gemma4DensePhysicalRoundResult(Gemma4DensePhysicalRoundResult &&) noexcept =
      default;
  Gemma4DensePhysicalRoundResult &
  operator=(Gemma4DensePhysicalRoundResult &&) noexcept = default;

  std::vector<ModelOperationResultPayload> results;
  std::vector<std::optional<std::int64_t>> selected_tokens;
  std::vector<std::uint8_t> aggregate_decode_completed;
  std::vector<Gemma4DensePhysicalEmbeddingObservation> embedding;
  std::vector<float> embedding_output_rows;
  Gemma4DensePhysicalObservation observation;
  bool vulkan_attention_deferred = false;

  // Retain descriptor-owned capacities while removing one round's payload.
  void clear() noexcept;
};

#ifdef VULFORMER_ENABLE_VULKAN
struct Gemma4DenseDeferredPhysicalResult {
  std::vector<ModelOperationResultPayload> results;
  std::vector<std::optional<std::int64_t>> selected_tokens;
  std::vector<std::uint8_t> aggregate_decode_completed;
  std::vector<bool> cancelled;
  std::vector<TransformerVulkanLayerResume> provider_dispositions;
  Gemma4DensePhysicalObservation observation;

  // Retain descriptor-owned capacities while removing one resume payload.
  void clear() noexcept;
};
#endif

enum class Gemma4DensePhysicalTestStage {
  Idle,
  Prepared,
  Executing,
  Executed,
  DeliveryInProgress,
  Delivered
};

class Gemma4PhysicalIdentityRegistry;

class Gemma4DensePhysicalExecutor {
public:
  Gemma4DensePhysicalExecutor(
      std::shared_ptr<const Gemma4DenseModelPackage> model,
      CpuAsyncExecutionRuntime &runtime,
      Gemma4DensePhysicalExecutionLimits limits
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {}
#endif
  );
  ~Gemma4DensePhysicalExecutor();
  Gemma4DensePhysicalExecutor(const Gemma4DensePhysicalExecutor &) = delete;
  Gemma4DensePhysicalExecutor &
  operator=(const Gemma4DensePhysicalExecutor &) = delete;

  Gemma4DensePhysicalRoundResult
  execute(std::span<const Gemma4DensePhysicalMember> members,
          std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
          Gemma4DensePhysicalObservationAssociation observation_association,
          bool capture_embedding_output = false);
  // Execute into caller-reserved storage so admitted service continuation
  // never allocates merely to retain ordered physical results.
  void execute_into(
      std::span<const Gemma4DensePhysicalMember> members,
      std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
      Gemma4DensePhysicalObservationAssociation observation_association,
      Gemma4DensePhysicalRoundResult &outcome,
      bool capture_embedding_output = false);
#ifdef VULFORMER_ENABLE_VULKAN
  Gemma4DenseDeferredPhysicalResult
  resume(std::span<const Gemma4DensePhysicalMember> members,
         std::span<const ProviderReadyRoute> ready,
         Gemma4DensePhysicalObservationAssociation observation_association);
  // Resume into caller-reserved storage under the same bounded descriptor
  // ownership used for the initial physical claim.
  void
  resume_into(std::span<const Gemma4DensePhysicalMember> members,
              std::span<const ProviderReadyRoute> ready,
              Gemma4DensePhysicalObservationAssociation observation_association,
              Gemma4DenseDeferredPhysicalResult &outcome);
  // Complete the physical evaluation tail as part of deferred resume; the
  // service applies the returned result under its original request leases.
  void resume_evaluation_into(
      std::span<const Gemma4DensePhysicalMember> members,
      std::span<const ProviderReadyRoute> ready,
      std::span<const ProviderSubmissionIdentity> submissions,
      const std::shared_ptr<CpuAsyncExecutionRuntime> &runtime,
      Gemma4DensePhysicalObservationAssociation observation_association,
      Gemma4DenseDeferredPhysicalResult &outcome);

#endif

  // Prepare reusable descriptor payloads from immutable service limits.
  void prepare_round_result(Gemma4DensePhysicalRoundResult &outcome) const;
#ifdef VULFORMER_ENABLE_VULKAN
  void
  prepare_deferred_result(Gemma4DenseDeferredPhysicalResult &outcome) const;
#endif

  Gemma4DensePhysicalObservationAssociation
  issue_observation_association() noexcept;
  bool validate_observation(
      Gemma4DensePhysicalObservationAssociation association,
      const Gemma4DensePhysicalObservation &observation) const noexcept;

  CpuPhysicalBatcherSnapshot batcher_snapshot() const noexcept;
  std::size_t shared_workspace_capacity_bytes() const noexcept;
  std::size_t maximum_packed_rows() const noexcept;
  std::size_t current_workspace_bytes() const noexcept;
  std::size_t workspace_high_water_bytes() const noexcept;
  std::size_t ready_count() const noexcept;
  std::size_t outstanding_claim_count() const noexcept;

  void test_hold_before_packed_execution(bool hold);
  void test_hold_inside_packed_execution(bool hold);
  void test_hold_after_packed_execution(bool hold);
  void test_hold_between_member_delivery(bool hold);
  void test_hold_inside_m17_gemm(bool hold);
  bool test_wait_inside_m17_gemm();
  void test_hold_before_physical_admission(bool hold);
  bool test_wait_before_physical_admission();
  bool test_wait_for_stage(ModelExecutionRequestId request,
                           Gemma4DensePhysicalTestStage stage);
  bool test_wait_for_workspace_use();
  void test_report_stall() const noexcept;
  bool test_wait_for_backpressure(std::uint64_t count);
  std::optional<Gemma4DensePhysicalTestStage>
  test_stage(ModelExecutionRequestId request) const;
  std::uint64_t test_backpressure_count() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::size_t gemma4_m17_gemm_target_width(std::size_t output_width,
                                         std::size_t ready_capacity,
                                         std::size_t split_alignment);

} // namespace vulformer
