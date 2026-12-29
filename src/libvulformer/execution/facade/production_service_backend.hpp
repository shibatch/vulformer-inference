#pragma once

#include "execution/observability/service_execution_activity.hpp"

#include "execution/protocol/kv_buffer_byte_usage.hpp"

#include "execution/observability/service_observation_read.hpp"
#include "execution/observability/service_token_throughput.hpp"
#include "execution/protocol/execution_slot_capacity.hpp"
#include "execution/protocol/attention_workspace_usage.hpp"

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/request_sampler.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/model_execution_task_identity.hpp"
#include "execution/protocol/projected_image_embedding.hpp"
#include "execution/service_runtime/retained_continuation.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <stop_token>
#include <vector>

namespace vulformer {

struct PagedTransformerCoordinatorTestObservation;
class TransformerVulkanBackend;

enum class ProductionEngineModelKind {
  DenseGemma4,
  DenseLlama,
  SmolLM3,
  Qwen2Moe,
  DenseQwen2,
  DenseQwen3,
  DenseGemma2,
  DenseGemma3,
  Mixtral,
  Gemma4Moe,
  Qwen3Moe,
  GptOss,
  DeepSeekV2,
  DeepSeekV3,
  Qwen3Next,
  Qwen35Dense,
  Qwen4Moe,
  DiffusionGemma
};

struct ProductionEngineGenerationConfig {
  std::size_t max_new_tokens = 0;
  std::set<std::int64_t> eos_token_ids;
  std::set<std::int64_t> suppressed_token_ids;
  GenerationLogitObserver logit_observer;
  GenerationTeacherForcing teacher_forcing;
  bool retain_history = false;
  RetainedContinuationStore::Handle parent_continuation;
  std::string rendering_identity = "tokens";
  BasicSamplingPolicy basic_sampling;
  std::uint32_t prefill_trace = 0;
  std::int64_t prefill_trace_received_ns = 0;
  GenerationTokenConstraint *output_constraint = nullptr;
  std::vector<DenseTransformerImageEmbedding> image_embeddings = {};
  bool bounded_token_publication = false;
};

struct ProductionEngineAppliedLimits {
  std::size_t ready_work = 0;
  std::size_t batch_members = 0;
  std::size_t packed_rows = 0;
  std::size_t execution_workspace_bytes = 0;
};

struct ProductionServiceMetadata {
  enum class TokenizerVocabularyBinding { Exact, Prefix };

  ProductionEngineModelKind model_kind = ProductionEngineModelKind::DenseGemma4;
  ModelInstanceAuthority model_instance;
  std::string model_id;
  std::string model_revision;
  std::size_t maximum_sequence_length = 0;
  std::size_t vocabulary_size = 0;
  std::size_t max_pending_submissions = 0;
  std::size_t max_completed_results = 0;
  bool owns_cpu_runtime = true;
  bool paged_kv = true;
  bool normalized_hidden_output = false;
  TokenizerVocabularyBinding tokenizer_vocabulary =
      TokenizerVocabularyBinding::Exact;
};

struct ProductionServiceSubmission {
  ModelExecutionRequestId request_id;
  std::vector<std::int64_t> prompt;
  ProductionEngineGenerationConfig generation;
  std::optional<ContinuationIdentity> retention_identity;
};

struct ProductionServiceHandle {
  ModelExecutionRequestId request_id;
  std::uint64_t request_epoch = 0;

  bool operator==(const ProductionServiceHandle &) const noexcept = default;
};

struct ProductionServiceResult {
  ProductionServiceHandle handle;
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  bool cancelled = false;
  RetainedContinuationStore::Handle continuation;
  std::size_t reused_prompt_tokens = 0;
  TensorHandle normalized_hidden_states;
};

class ProductionServiceSnapshotEvidence {
public:
  virtual ~ProductionServiceSnapshotEvidence() = default;
};

template <typename Snapshot>
class ProductionTypedServiceSnapshotEvidence final
    : public ProductionServiceSnapshotEvidence {
public:
  explicit ProductionTypedServiceSnapshotEvidence(Snapshot value)
      : value_(std::move(value)) {}

  const Snapshot &value() const noexcept { return value_; }

private:
  Snapshot value_;
};

struct ProductionServiceSnapshot {
  std::uint64_t admitted_requests = 0, prefill_tokens = 0, generated_tokens = 0;
  std::uint64_t mtp_verification_rounds = 0, mtp_candidate_tokens = 0,
                mtp_accepted_candidate_tokens = 0;
  std::size_t pending = 0;
  std::size_t executing = 0;
  std::size_t retained_results = 0;
  std::size_t runtime_workers = 0;
  std::size_t runtime_live_workers = 0;
  struct FixedPool {
    std::size_t physical_bytes = 0;
    std::size_t free_pages = 0;
    std::size_t reserved_pages = 0;
    std::size_t occupied_pages = 0;
    std::size_t retiring_pages = 0;
    KvBufferByteUsage usage;
  };
  std::optional<FixedPool> fixed_pool;
  struct DeviceFixedPool {
    std::string device_name;
    FixedPool pool;
    bool command_cache_available = false;
    std::uint64_t command_cache_lookups = 0, command_cache_hits = 0;
    std::uint64_t command_cache_misses = 0, command_cache_insertions = 0;
    std::uint64_t command_cache_evictions = 0;
  };
  std::vector<DeviceFixedPool> device_fixed_pools;
  std::size_t gpu_only_default_total_tokens = 0;
  std::size_t resident_gpu_kv_pages = 0, resident_cpu_kv_pages = 0;
  std::size_t resident_adaptive_cpu_kv_bytes = 0;
  std::size_t resident_gpu_kv_layers = 0, resident_cpu_kv_layers = 0;
  std::size_t resident_cpu_kv_model_layers = 0;
  std::size_t active_cpu_kv_model_layers = 0;
  std::uint64_t kv_compactions = 0, kv_compaction_copied_bytes = 0;
  std::uint64_t request_owned_prefill_layer_rows = 0;
  std::uint64_t compiled_prefill_layer_rows = 0;
  bool fast_execution_available = false;
  struct FastExecution {
    std::uint64_t whole_token_rounds = 0;
    std::uint64_t whole_token_member_steps = 0;
    std::uint64_t segment_cpu_visits = 0;
    std::uint64_t segment_gpu_visits = 0;
    std::uint64_t segment_phase_reuses = 0;
    std::uint64_t singleton_gpu_direct_visits = 0;
    std::uint64_t ordinary_gpu_decode_layer_visits = 0;
    std::uint64_t direct_program_builds = 0;
    std::uint64_t direct_program_hits = 0;
    std::uint64_t direct_program_invalidations = 0;
    std::uint64_t segment_phase_invalidations = 0;
  } fast_execution;
  std::shared_ptr<const ProductionServiceSnapshotEvidence> evidence;
};

template <typename Snapshot>
const Snapshot &
production_service_evidence(const ProductionServiceSnapshot &snapshot) {
  const auto *typed =
      dynamic_cast<const ProductionTypedServiceSnapshotEvidence<Snapshot> *>(
          snapshot.evidence.get());
  if (!typed)
    throw std::invalid_argument("production service evidence type mismatch");
  return typed->value();
}

// Own prepared inputs and the selected native service's private resource
// grants. The backend outlives the batch. A commit attempt consumes the attempt,
// leaving retirement inventory for caller-controlled disposal. A batch
// destroyed before commitment has accepted no numerical work.
class ProductionServicePreparedBatch {
public:
  virtual ~ProductionServicePreparedBatch() = default;
  virtual std::vector<ProductionServiceHandle> commit() = 0;
};

class ProductionServiceBackend {
public:
  using CompletionCallback = std::function<void(std::uint64_t)>;
  using ProgressCallback = std::function<bool(std::uint64_t, std::int64_t)>;

  virtual ~ProductionServiceBackend() = default;
  virtual const ProductionServiceMetadata &metadata() const noexcept = 0;
  virtual std::unique_ptr<ProductionServicePreparedBatch>
  prepare_batch(std::vector<ProductionServiceSubmission> submissions,
                std::stop_token cancelled = {}) = 0;
  virtual ExecutionSlotCapacity reserve_execution_slots(std::size_t) {
    return ExecutionSlotCapacity::Unsupported;
  }
  virtual ExecutionSlotRetirement reclaim_idle_execution_slots(std::size_t,
                                                                std::size_t) {
    return ExecutionSlotRetirement::Unavailable;
  }
  virtual std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept = 0;
  virtual void start() = 0;
  virtual bool cancel(ProductionServiceHandle handle) = 0;
  virtual void resume_progress(ProductionServiceHandle handle) noexcept = 0;
  virtual std::optional<ProductionServiceResult>
  wait_result(ProductionServiceHandle handle) = 0;
  virtual void set_completion_callback(CompletionCallback callback) = 0;
  virtual void set_progress_callback(ProgressCallback callback) = 0;
  // Services without asynchronous idle GPU KV eviction never emit this event.
  virtual void set_admission_capacity_callback(std::function<void()>) {}
  virtual ProductionServiceSnapshot snapshot() const = 0;
  virtual ServiceObservationRead request_observation(bool) const {
    return {ServiceObservationAvailability::NotSupported, {}};
  }
  virtual std::shared_ptr<const ServiceTokenThroughput> token_throughput() const {
    return {};
  }
  // Non-Vulkan services have no shared attention pool to report.
  virtual std::vector<AttentionWorkspaceUsage> attention_workspace_usage(bool) const {
    return {};
  }
  virtual std::string request_diagnostics(ProductionServiceHandle) {
    return "request diagnostics unavailable for this service";
  }
  virtual void shutdown() = 0;
  virtual bool release_continuation(RetainedContinuationStore::Handle) {
    return false;
  }

  virtual void test_only_hold_before_admission(bool) {
    throw std::invalid_argument(
        "before-admission control is unavailable for this service");
  }
  virtual bool test_only_wait_before_admission() {
    throw std::invalid_argument(
        "before-admission wait is unavailable for this service");
  }
  virtual void test_only_hold_admitted_work(bool) {
    throw std::invalid_argument(
        "admitted-work control is unavailable for this service");
  }
  virtual void test_only_hold_planning_claims(bool) {
    throw std::invalid_argument(
        "planning control is unavailable for this service");
  }
  virtual void test_only_hold_new_physical_claims(bool) {
    throw std::invalid_argument(
        "physical-frontier control is unavailable for this service");
  }
  virtual bool test_only_wait_inside_admitted_work() {
    throw std::invalid_argument(
        "admitted-work wait is unavailable for this service");
  }
  virtual void test_only_set_coordinator_event_hook(
      void *, void (*)(void *, PagedTransformerCoordinatorTestObservation)
                  noexcept) {
    throw std::invalid_argument(
        "coordinator event hook is unavailable for this service");
  }
#ifdef VULFORMER_ENABLE_VULKAN
  virtual void test_only_set_physical_after_import_hook(
      void *, void (*)(void *, const TransformerVulkanBackend *, std::size_t,
                       int) noexcept) {
    throw std::invalid_argument(
        "physical import hook is unavailable for this service");
  }
#endif
  virtual void test_only_hold_vulkan_expert_dispatch(bool) {
    throw std::invalid_argument(
        "Vulkan expert dispatch hold is unavailable for this service");
  }
  virtual void test_only_wait_vulkan_expert_members(std::size_t) {
    throw std::invalid_argument(
        "Vulkan expert member wait is unavailable for this service");
  }
};

} // namespace vulformer
