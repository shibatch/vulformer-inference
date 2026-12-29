#pragma once

#include "execution/facade/production_memory_snapshot.hpp"
#include "execution/facade/execution_slot_idle_period.hpp"
#include "execution/facade/production_service_backend.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"

#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

class Tokenizer;

namespace vulformer {

struct ProductionEngineConfig;
struct ProductionEngineConstruction;

enum class ProductionEngineLifecycle { Open, Closing, Closed };
enum class ProductionEngineRequestState { Submitted, Executing, Terminal };
enum class ProductionEngineSubmitStatus {
  Accepted,
  Closing,
  InvalidInput,
  CapacityExceeded,
  ExecutionSlotsExhausted,
  WouldBlock
};
enum class ProductionEngineStartStatus {
  Started,
  AlreadyStarted,
  InvalidHandle,
  Terminal,
  Closing,
  CapacityExceeded,
  ExecutionSlotsExhausted,
  WouldBlock,
  Rejected,
  InvalidInput
};
enum class ProductionEngineCancelStatus {
  Cancelled,
  AlreadyTerminal,
  InvalidHandle
};
enum class ProductionEngineWaitStatus { Ready, NotStarted, InvalidHandle };
enum class ProductionEngineTimedWaitStatus {
  Ready,
  WouldBlock,
  Timeout,
  InvalidHandle
};
enum class ProductionEngineTakeStatus { Taken, NotReady, InvalidHandle };
enum class ProductionEngineCloseStatus { Complete, ResultsRetained };

struct ProductionEngineProgressObserver {
  void *context = nullptr;
  void (*bind_identity)(void *, std::uint64_t) noexcept = nullptr;
  bool (*publish_token)(void *, std::uint64_t, std::int64_t) noexcept = nullptr;
  void (*publish_terminal)(
      void *,
      const std::shared_ptr<const struct ProductionEngineResult> &) noexcept =
      nullptr;
  // The callback can report backpressure without waiting for its consumer.
  bool bounded_token_publication = false;
};

class ProductionEngineRequestHandle {
public:
  ProductionEngineRequestHandle() = default;
  ProductionEngineRequestHandle(const ProductionEngineRequestHandle &) = delete;
  ProductionEngineRequestHandle &
  operator=(const ProductionEngineRequestHandle &) = delete;
  ProductionEngineRequestHandle(ProductionEngineRequestHandle &&) noexcept;
  ProductionEngineRequestHandle &
  operator=(ProductionEngineRequestHandle &&) noexcept;

  explicit operator bool() const noexcept;
  std::uint64_t request_identity() const noexcept { return request_identity_; }

private:
  ProductionEngineRequestHandle(std::uint64_t engine_identity,
                                std::uint64_t request_identity,
                                std::uint64_t request_epoch,
                                std::uint64_t authority) noexcept;
  friend class ProductionEngineFacade;
  std::uint64_t engine_identity_ = 0;
  std::uint64_t request_identity_ = 0;
  std::uint64_t request_epoch_ = 0;
  std::uint64_t authority_ = 0;
};

struct ProductionEngineResult {
  std::uint64_t request_identity = 0;
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  bool cancelled = false;
  RetainedContinuationStore::Handle continuation;
  std::size_t reused_prompt_tokens = 0;
  TensorHandle normalized_hidden_states;
};

struct ProductionEngineSubmission {
  ProductionEngineSubmitStatus status =
      ProductionEngineSubmitStatus::InvalidInput;
  ProductionEngineRequestHandle handle;
  std::string diagnostic;
};

struct ProductionEngineForwardInput {
  std::vector<std::int64_t> prompt;
  ProductionEngineProgressObserver observer;
};

struct ProductionEngineBatchSubmission {
  ProductionEngineSubmitStatus status =
      ProductionEngineSubmitStatus::InvalidInput;
  std::vector<ProductionEngineRequestHandle> handles;
  std::string diagnostic;
};

struct ProductionEngineWaitResult {
  ProductionEngineWaitStatus status = ProductionEngineWaitStatus::InvalidHandle;
  std::shared_ptr<const ProductionEngineResult> result;
};

struct ProductionEngineTimedWaitResult {
  ProductionEngineTimedWaitStatus status =
      ProductionEngineTimedWaitStatus::InvalidHandle;
  std::shared_ptr<const ProductionEngineResult> result;
};

struct ProductionEngineTakeResult {
  ProductionEngineTakeStatus status = ProductionEngineTakeStatus::InvalidHandle;
  std::shared_ptr<const ProductionEngineResult> result;
};

struct ProductionEngineCapability {
  ProductionEngineModelKind model_kind = ProductionEngineModelKind::DenseGemma4;
  bool token_generation = true;
  bool normalized_hidden_output = false;
  bool text_generation = false;
  bool cpu_float32 = true;
  bool m17_bounded_runtime = true;
  bool paged_kv = true;
};

struct ProductionEngineSnapshot {
  std::uint64_t engine_identity = 0;
  ModelInstanceAuthority model_instance;
  ProductionEngineLifecycle lifecycle = ProductionEngineLifecycle::Open;
  std::string model_id;
  std::string model_revision;
  ProductionEngineCapability capability;
  bool owns_cpu_runtime = true;
  std::size_t submitted = 0;
  std::size_t executing = 0;
  std::size_t terminal = 0;
  std::size_t cancelled = 0;
  std::size_t taken = 0;
  std::size_t retained_results = 0;
  std::size_t facade_capacity = 0;
  ProductionEngineAppliedLimits applied_limits;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  ComputationMode computation_mode =
      ComputationMode::Performance;
  ProductionMemorySnapshot memory;
  ProductionServiceSnapshot service;
};

struct ProductionEngineAdmission {
  std::size_t allocated_slots = 0;
  std::size_t limit = 0;
  std::size_t in_use = 0;
};

class ProductionEngineFacade {
public:
  explicit ProductionEngineFacade(ProductionEngineConfig config);
  explicit ProductionEngineFacade(ProductionEngineConstruction construction);
  ~ProductionEngineFacade();
  ProductionEngineFacade(const ProductionEngineFacade &) = delete;
  ProductionEngineFacade &operator=(const ProductionEngineFacade &) = delete;

  ProductionEngineSubmission
  submit_tokens(std::vector<std::int64_t> prompt,
                ProductionEngineGenerationConfig generation);
  ProductionEngineSubmission
  submit_text(std::string text, ProductionEngineGenerationConfig generation);
  ProductionEngineSubmission
  submit_and_start_tokens(std::vector<std::int64_t> prompt,
                          ProductionEngineGenerationConfig generation,
                          ProductionEngineProgressObserver observer = {});
  ProductionEngineSubmission
  submit_and_start_forward_tokens(std::vector<std::int64_t> prompt,
                                  ProductionEngineProgressObserver observer = {});
  ProductionEngineBatchSubmission submit_and_start_forward_batch(
      std::vector<ProductionEngineForwardInput> inputs);
  ProductionEngineSubmission
  submit_and_start_text(std::string text,
                        ProductionEngineGenerationConfig generation);
  ProductionEngineStartStatus
  start(const ProductionEngineRequestHandle &handle);
  ProductionEngineStartStatus
  start_batch(std::span<const ProductionEngineRequestHandle *const> handles);
  ProductionEngineCancelStatus
  cancel(const ProductionEngineRequestHandle &handle);
  void resume_progress(const ProductionEngineRequestHandle &handle) noexcept;
  ProductionEngineWaitResult wait(const ProductionEngineRequestHandle &handle);
  ProductionEngineTimedWaitResult
  wait_for(const ProductionEngineRequestHandle &handle,
           std::chrono::milliseconds timeout);
  ProductionEngineTakeResult
  take_result(ProductionEngineRequestHandle &&handle);
  ProductionEngineCloseStatus close();
  ProductionEngineSubmitStatus set_admission_limit(std::size_t limit);
  std::optional<ProductionEngineAdmission> try_admission() const;
  bool release_continuation(RetainedContinuationStore::Handle handle);
  void set_admission_capacity_callback(std::function<void()> callback) {
    backend_->set_admission_capacity_callback(std::move(callback));
  }
  ProductionEngineSnapshot snapshot() const;
  ServiceObservationRead request_observation(bool include_kv_slots) const;
  std::optional<ServiceTokenThroughput::History> token_throughput() const {
    return token_throughput_ ? std::optional(token_throughput_->recent())
                             : std::nullopt;
  }
  std::vector<AttentionWorkspaceUsage> attention_workspace_usage(bool consume) const;
  std::string request_diagnostics(
      const ProductionEngineRequestHandle &handle);
  void test_only_release_before_admission();
  void test_only_wait_for_progress_before_submit_return(bool wait);
  void test_only_fail_next_start_preparation();
  void test_only_hold_next_before_admission(bool hold);
  bool test_only_wait_before_admission();
  void test_only_hold_next_admitted_work(bool hold);
  void test_only_hold_planning_claims(bool hold);
  void test_only_hold_new_physical_claims(bool hold);
  bool test_only_wait_inside_admitted_work();
  void test_only_set_coordinator_event_hook(
      void *, void (*)(void *, PagedTransformerCoordinatorTestObservation)
                  noexcept);
#ifdef VULFORMER_ENABLE_VULKAN
  void test_only_set_physical_after_import_hook(
      void *, void (*)(void *, const TransformerVulkanBackend *, std::size_t,
                       int) noexcept);
#endif
  void test_only_hold_vulkan_expert_dispatch(bool hold);
  void test_only_wait_vulkan_expert_members(std::size_t count);

private:
  friend class ProductionEngineFacadeTestAccess;
  struct Request;
  struct AdmissionCohort;
  class SubmissionClaim {
  public:
    explicit SubmissionClaim(ProductionEngineFacade &owner) noexcept;
    ~SubmissionClaim();
    SubmissionClaim(const SubmissionClaim &) = delete;
    SubmissionClaim &operator=(const SubmissionClaim &) = delete;
    SubmissionClaim &operator=(SubmissionClaim &&) = delete;

  private:
    ProductionEngineFacade *owner_ = nullptr;
  };
  ProductionEngineSubmission
  submit_owned(std::vector<std::int64_t> prompt,
               ProductionEngineGenerationConfig generation);
  ProductionEngineSubmission
  submit_owned_locked(std::vector<std::int64_t> prompt,
                      ProductionEngineGenerationConfig generation,
                      bool wait_for_capacity,
                      std::unique_lock<std::mutex> &lock);
  ProductionEngineStartStatus start_batch_locked(
      std::span<const ProductionEngineRequestHandle *const> handles,
      std::unique_lock<std::mutex> &lock);
  void complete_submitted_cancellation_locked(
      const ProductionEngineRequestHandle &handle,
      std::unique_lock<std::mutex> &lock);
  ProductionEngineSubmission
  submit_and_start_owned(std::vector<std::int64_t> prompt,
                         ProductionEngineGenerationConfig generation,
                         ProductionEngineProgressObserver observer);
  Request *find_request_locked(const ProductionEngineRequestHandle &handle);
  const Request *
  find_request_locked(const ProductionEngineRequestHandle &handle) const;
  void translate_result(Request &request,
                        ProductionServiceResult &&result) noexcept;
  void collect_result(std::uint64_t request_identity,
                      ProductionServiceHandle handle) noexcept;
  void observe_execution_slot_occupancy_locked() noexcept;
  ExecutionSlotRetirement reclaim_idle_execution_slot(
      std::unique_lock<std::mutex> &lock, bool admission_pressure = false);
  void collect_after_shutdown() noexcept;
  void register_native_completion(
      std::uint64_t request_identity,
      ProductionEngineProgressObserver observer) noexcept;
  void unregister_native_completion(std::uint64_t request_identity) noexcept;
  void enqueue_completion(std::uint64_t request_identity) noexcept;
  bool publish_progress(std::uint64_t request_identity,
                        std::int64_t token) noexcept;
  void completion_observer_main() noexcept;
  void stop_completion_observer() noexcept;
  void settle_admission_cohort_locked(
      const std::shared_ptr<AdmissionCohort> &cohort,
      std::unique_lock<std::mutex> &lock);
  void rollback_unpublished_request_locked(
      const ProductionEngineRequestHandle &) noexcept;
  void reclaim_unpublished_identity_locked(std::uint64_t identity,
                                           std::uint64_t authority) noexcept;
  void test_only_stop_dense_gemma_service();
  void test_only_consume_dense_gemma_result(
      const ProductionEngineRequestHandle &handle);
  void test_only_mismatch_dense_gemma_result_epoch(
      const ProductionEngineRequestHandle &handle);

  const std::uint64_t engine_identity_;
  const ModelInstanceAuthority model_instance_;
  const std::string model_id_;
  const std::string model_revision_;
  ProductionEngineModelKind model_kind_ =
      ProductionEngineModelKind::DenseGemma4;
  std::unique_ptr<ProductionServiceBackend> backend_;
  // Immutable independent observation owner; reads survive backend shutdown
  // without entering the facade's admission/result/coordinator mutex.
  const std::shared_ptr<const ServiceTokenThroughput> token_throughput_;
  const std::shared_ptr<const ServiceExecutionActivity> execution_activity_;
  std::shared_ptr<Tokenizer> tokenizer_;
  std::size_t maximum_sequence_length_ = 0;
  std::size_t vocabulary_size_ = 0;
  bool normalized_hidden_output_ = false;
  std::size_t max_pending_submissions_ = 0;
  std::size_t max_completed_results_ = 0;
  // Guarded by mutex_. A zero limit leaves request capacity with the backend.
  ProductionEngineAdmission admission_;
  bool owns_cpu_runtime_ = true;
  ProductionEngineCapability capability_;
  ProductionEngineAppliedLimits applied_limits_;
  const ActivationStorageMode activation_storage_ =
      ActivationStorageMode::Float32;
  const ComputationMode computation_mode_ =
      ComputationMode::Performance;
  std::function<ProductionMemorySnapshot()> memory_snapshot_;
  const std::chrono::milliseconds batch_wait_timeout_;
  const bool immediate_prefill_start_ = false;
  const bool host_result_retention_ = false;
  const bool dynamic_execution_slots_ = false;
  const bool wait_for_occupied_execution_slots_ = false;
  ExecutionSlotIdlePeriod execution_slot_idle_period_;
  // Host admission records whose backend results have not been collected;
  // this includes logically finished requests and is not Executing.
  std::size_t uncollected_service_request_count_ = 0;
  bool slot_growth_in_progress_ = false;
  // Guarded by mutex_. A queued caller reuses a slot before requesting growth again.
  bool slot_growth_waiting_for_reuse_ = false;
  bool slot_reclamation_in_progress_ = false;
  const std::size_t diagnostic_cohort_size_ = 0;
  std::string last_start_capacity_diagnostic_;
  mutable std::mutex mutex_;
  std::mutex close_mutex_;
  mutable std::mutex tokenizer_mutex_;
  std::condition_variable cv_;
  struct NativeCompletionSlot {
    std::uint64_t identity = 0;
    ProductionEngineProgressObserver observer;
    bool registered = false;
    bool notified = false;
    bool progress_seen = false;
  };
  std::mutex completion_mutex_;
  std::condition_variable completion_cv_;
  std::vector<NativeCompletionSlot> completion_slots_;
  std::vector<std::uint64_t> completion_ring_;
  std::size_t completion_head_ = 0;
  std::size_t completion_count_ = 0;
  std::thread completion_observer_;
  bool completion_stop_ = false;
  bool execution_slot_event_pending_ = false;
  bool test_only_wait_for_progress_before_submit_return_ = false;
  ProductionEngineLifecycle lifecycle_ = ProductionEngineLifecycle::Open;
  bool close_requested_ = false;
  bool service_started_ = false;
  bool service_shutdown_complete_ = false;
  std::optional<ProductionServiceSnapshot> final_service_snapshot_;
  ServiceObservationRead final_observation_, final_kv_map_;
  std::size_t submission_claims_ = 0;
  int test_only_text_preparation_failures_ = 0;
  int test_only_request_preparation_failures_ = 0;
  int test_only_start_preparation_failures_ = 0;
  bool test_only_hold_after_text_accept_ = false;
  bool test_only_text_accept_waiting_ = false;
  std::shared_ptr<AdmissionCohort> admission_cohort_;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests_;
  struct UnpublishedIdentity {
    std::uint64_t identity = 0;
    std::uint64_t authority = 0;
  };
  std::vector<UnpublishedIdentity> unpublished_identities_;
  std::uint64_t next_request_identity_ = 1;
  std::uint64_t next_authority_ = 1;
  std::size_t taken_ = 0;
};

} // namespace vulformer
