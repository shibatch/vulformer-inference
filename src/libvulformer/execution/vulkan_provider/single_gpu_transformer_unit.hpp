#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "execution/vulkan_provider/quantized_vulkan_gemm.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/transformer_attention_provider.hpp"
#include "execution/vulkan_provider/vulkan_recorded_command_key.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <compare>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vulformer {

struct SingleGpuPostAttentionQuantizedBatchScratch;
using SingleGpuRetainedCommandBinding =
    std::variant<SingleGpuRetainedFloat32CommandBinding,
                 QuantizedVulkanRetainedCommandBinding>;
class SingleGpuAttentionRecording;
// One bounded LRU for immutable compute and attention recordings across all
// routes/layers. Entries never retain current parameter or workspace pins.
// Current generations keep their recording owners independently of eviction.
class SingleGpuRetainedCommandCache final {
public:
  static constexpr std::size_t default_entries = kVulkanRetainedCommandCacheDefaultEntries;
  explicit SingleGpuRetainedCommandCache(std::string diagnostic_name = {},
                                       std::size_t entries = default_entries);
  struct Statistics {
    std::uint64_t lookups = 0, hits = 0, misses = 0;
    std::uint64_t insertions = 0, evictions = 0;
    std::uint64_t prerecorded = 0, first_uses = 0, discarded = 0;
    std::uint64_t peak_recorders = 0;
  };
  Statistics statistics() noexcept;
  std::optional<Statistics> try_statistics() noexcept;
  // Drain current readers before retiring model/runtime root generations.
  void clear();
  std::size_t test_only_entry_count();
  std::size_t plan_recordings(const VulkanRuntime &runtime,
                              std::span<const VulkanCommandRecordingCohort> cohorts);
  bool record_one(const std::shared_ptr<VulkanRuntime> &runtime);

private:
  static bool command_available_for_pinning(
      const VulkanRetainedComputeCommand &command) noexcept;
  struct ComputeRecording {
    std::vector<VulkanRetainedComputeCommand> commands;
    bool gemm = false;
    bool available_for_pinning() const noexcept;
  };
  using AttentionRecording = std::shared_ptr<SingleGpuAttentionRecording>;
  enum class RecordingKind { Direct, Quantized, OrdinaryAttention, CompiledAttention };
  struct RecordingGroup {
    std::uintptr_t runtime;
    RecordingKind kind;
    VulkanRecordedCommandKey encoding;
    auto operator<=>(const RecordingGroup &) const = default;
  };
  struct RecordingKey {
    RecordingGroup group;
    std::size_t token_capacity = 0;
    auto operator<=>(const RecordingKey &) const = default;
    std::string to_string() const;
  };
  struct Entry {
    std::shared_ptr<VulkanRuntime> runtime;
    std::size_t operation = 0; // A diagnostic label, never part of identity.
    std::variant<ComputeRecording, AttentionRecording> recording;
    const RecordingKey *key = nullptr;
    Entry **recency_ticket = nullptr;
    bool awaiting_first_use = false;
  };
  using ComputeBody = PreparedSingleGpuFloat32Dispatch::RootedComputeBody;
  static RecordingKey direct_key(const VulkanRuntime &runtime,
                                const SingleGpuRetainedFloat32CommandBinding &binding);
  void learn_compute_body(const VulkanRuntime &runtime, ComputeBody body);
  static std::optional<RecordingKey> compute_recording_key(
      const VulkanRuntime &runtime, const PreparedSingleGpuFloat32Dispatch *direct,
      const PreparedQuantizedVulkanGemm *quantized);
  static void trace_miss(const VulkanRuntime &runtime, const RecordingKey *key,
                         std::size_t operation, bool covering_entry);
  bool pin_recording(const VulkanRuntime &runtime,
                     const std::optional<RecordingKey> &key, std::size_t operation,
                     std::span<VulkanRetainedComputeCommand> commands);
  void remember(RecordingKey key, std::size_t operation, bool gemm,
                std::span<const VulkanRetainedComputeCommand> commands,
                const std::shared_ptr<VulkanRuntime> &runtime);
  void remember_attention(const AttentionRecording &record);
  // A producer may finish after demand, cache invalidation or saturation.
  // Check its generation under the same lock that publishes the entry.
  void remember_entry(RecordingKey key, Entry entry,
                      std::optional<std::uint64_t> preparation = std::nullopt);
  void mark_used(Entry &entry);
  void compact_recency();

  // Under mutex_: exact encoding selects the family and lower_bound starts
  // at the first covering capacity. Only eligibility can skip an entry.
  // With C entries, K key words and B covering capacities inspected, lookup
  // compares up to O(K * (log C + B)) words plus the eligibility checks.
  template <class Accept>
  Entry *find_recording(const RecordingKey &key, const Accept &accept) {
    for (auto it = entries_.lower_bound(key);
         it != entries_.end() && it->first.group == key.group; ++it) {
      if (accept(it->second))
        return &it->second;
    }
    return nullptr;
  }

  // Lookup and pinning share the cache lock. Eligibility may check command
  // lanes, and pinning may allocate the invocation wrapper.
  // Neither records or submits commands or waits for GPU completion.
  template <class Accept, class Pin>
  bool select_attention(const VulkanRuntime &runtime, const RecordingKey &key,
                        const Accept &accept, const Pin &pin) {
    bool covering_entry = false;
    {
      std::lock_guard lock(mutex_);
      ++statistics_.lookups;
      auto *selected = find_recording(key, [&](const Entry &entry) {
        covering_entry = true;
        return accept(*std::get<AttentionRecording>(entry.recording));
      });
      if (selected) {
        pin(std::get<AttentionRecording>(selected->recording));
        mark_used(*selected);
        ++statistics_.hits;
        selected->runtime->instrumentation().retained_attention_cache_hits.fetch_add(
            1, std::memory_order_relaxed);
        return true;
      }
      ++statistics_.misses;
    }
    trace_miss(runtime, &key, 0, covering_entry);
    return false;
  }
  std::mutex mutex_;
  std::size_t capacity_;
  Statistics statistics_;
  std::uint64_t generation_ = 0;
  std::map<RecordingKey, ComputeBody> compute_bodies_;
  std::map<RecordingKey, ComputeBody> queued_;
  std::map<RecordingKey, std::uint64_t> recording_;
  std::vector<VulkanCommandRecordingCohort> planned_cohorts_;
  std::map<RecordingKey, Entry> entries_;
  // Map nodes and deque element addresses remain stable over insertions.
  // Each live entry points back to its one current recency ticket.
  std::deque<Entry *> recency_;
  friend struct SingleGpuRetainedCommandCacheTestPeer;
  friend class PreparedSingleGpuTransformerGemm;
  friend class PreparedSingleGpuPagedAttention;
  friend class SingleGpuPagedAttentionAuthority;
  friend class SingleGpuCompiledDecodeAttention;
};

class SingleGpuSecondaryCommandBatchScratch;
class SingleGpuPhaseCommandRecordingExecutor;
class SingleGpuTransformerEvaluationCommandScratch;
class SingleGpuTransformerRetainedDecodeCommands;
class SingleGpuRetainedSegmentBankPool;
struct VulkanKvPhysicalPage;
class SingleGpuTransformerUnitAuthority;
class TransformerVulkanBackend;

struct SingleGpuTransformerUnitIdentity {
  RequestId request;
  ServingJobId job;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_begin = 0;
  std::uint64_t request_epoch = 0;
  std::uint64_t transaction = 0;
  int layer = -1;
  CpuExecutionGroupIdentity attention_group;
};

enum class SingleGpuRopeKind { SplitHalf, InterleavedPair };

struct SingleGpuTransformerUnitGeometry {
  std::size_t rows = 0;
  std::size_t hidden_width = 0;
  std::size_t query_heads = 0;
  std::size_t kv_heads = 0;
  std::size_t key_head_dimension = 0;
  std::size_t value_head_dimension = 0;
  std::size_t ffn_width = 0;
  std::size_t position_begin = 0;
  std::size_t rotary_dimension = 0;
  SingleGpuRopeKind rope_kind = SingleGpuRopeKind::SplitHalf;
  // The reader's key/value dimensions describe latent operands. Rotary keys
  // live in the independent physical value page and may be wider than latent.
  std::size_t latent_rotary_dimension = 0;
};

struct SingleGpuTransformerUnitResources {
  std::size_t visible_pages = 0;
  std::size_t tiles = 0;
  std::size_t summaries = 0;
  std::size_t reductions = 0;
  std::size_t compute_dispatches = 0;
  std::size_t physical_claims = 0;
  std::size_t packed_members = 0;
  std::size_t prepared_transfers = 0;
  std::size_t transferred_roots = 0;
  std::size_t transfer_completions = 0;
  std::size_t descriptor_sets = 0;
  std::size_t descriptors = 0;
  std::size_t command_buffers = 0;
  std::size_t fences = 0;
  std::size_t timestamp_query_pairs = 0;
  std::size_t completion_routes = 0;
  std::size_t attention_provider_groups = 0;
  std::size_t attention_provider_runnables = 0;
  std::size_t attention_provider_completions = 0;
  std::size_t committed_page_h2d_transfers = 0;
  std::size_t committed_page_h2d_bytes = 0;
  std::size_t retained_host_bytes = 0;
  std::size_t retained_device_bytes = 0;
  std::size_t attention_clipped_page_bytes = 0;
  std::size_t attention_workspace_bytes = 0;
  std::size_t staging_bytes = 0;
};

enum class SingleGpuResidentRootKind {
  ImmutableModelTensor,
  PredecessorOutput
};

class PreparedSingleGpuTransformerUnit;
struct SingleGpuTransformerUnitPreparation;
struct SingleGpuTransformerUnitLimits;
class SingleGpuRootRequirementAuthority;
class SingleGpuRootManifestAuthority;
class SingleGpuHostRootAuthority;

// Names one exact immutable descriptor range frozen by a grouped packed expert
// atlas. Payload ranges retain packed matrices; Bias and OffsetTable retain the
// model-static selection metadata used by the same grouped dispatch.
enum class SingleGpuGroupedExpertAtlasRootKind {
  Payload0,
  Payload1,
  Bias,
  OffsetTable,
};

struct SingleGpuImmutableRootBindingSpec {
  std::string binding_key;
  std::string root_key;
  VulkanBufferSlice destination;
  std::size_t source_relative_offset = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
};

struct SingleGpuImmutableResidentUploadSpec {
  VulkanBufferSlice destination;
  std::shared_ptr<const void> model_package_owner;
  std::shared_ptr<const TensorStorage> source_storage;
  std::uint64_t model_package_identity = 0;
  std::uint64_t tensor_identity = 0;
  std::uint64_t source_payload_identity = 0;
  std::uint64_t upload_generation = 0;
  std::size_t source_offset_bytes = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
};

struct SingleGpuPredecessorCompletionSpec {
  VulkanBufferSlice destination;
  RequestId request;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_identity = 0;
  std::uint64_t request_epoch = 0;
  std::uint64_t storage_generation = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
};

// Owns one independent dispatch and its exact post-completion root identity.
struct SingleGpuPredecessorDispatchCompletion {
  PreparedSingleGpuFloat32Dispatch dispatch;
  SingleGpuPredecessorCompletionSpec spec;
};

class SingleGpuResidentRootAuthority {
public:
  SingleGpuResidentRootAuthority() noexcept = default;
  explicit operator bool() const noexcept;
  SingleGpuResidentRootKind kind() const noexcept;
  const VulkanBufferSlice &destination() const noexcept;
  std::uint64_t runtime_identity() const noexcept;
  const std::string &semantic_role() const noexcept;
  std::uint32_t representation_revision() const noexcept;
  bool authenticates(const SingleGpuTransformerUnitIdentity &identity,
                     const VulkanRuntime &runtime) const noexcept;
  SingleGpuResidentRootAuthority
  immutable_subrange(VulkanBufferSlice destination,
                     std::size_t source_relative_offset,
                     std::string semantic_role) const;

private:
  struct Impl;
  // Root preparation is private: only execution owners may expose it after
  // successful GPU completion, never as an unchecked completed-root factory.
  static void
  validate_predecessor_dispatch(const PreparedSingleGpuFloat32Dispatch &,
                                const SingleGpuPredecessorCompletionSpec &);
  static SingleGpuResidentRootAuthority
      prepare_predecessor_root(SingleGpuPredecessorCompletionSpec);
  explicit SingleGpuResidentRootAuthority(std::shared_ptr<const Impl>) noexcept;
  std::shared_ptr<const Impl> impl_;
  friend SingleGpuResidentRootAuthority
      execute_single_gpu_immutable_upload_and_seal(
          PreparedVulkanTransfer, SingleGpuImmutableResidentUploadSpec);
  friend SingleGpuResidentRootAuthority
      seal_single_gpu_completed_immutable_upload(
          PreparedVulkanTransfer, SingleGpuImmutableResidentUploadSpec);
  friend SingleGpuResidentRootAuthority
      execute_single_gpu_predecessor_dispatch_and_seal(
          PreparedSingleGpuFloat32Dispatch, SingleGpuPredecessorCompletionSpec);
  friend std::vector<SingleGpuResidentRootAuthority>
      execute_single_gpu_predecessor_cohort_dispatch_and_seal(
          PreparedSingleGpuFloat32Dispatch,
          std::span<SingleGpuPredecessorCompletionSpec>);
  friend std::vector<SingleGpuResidentRootAuthority>
  execute_single_gpu_predecessor_dispatch_batch_and_seal(
      std::span<SingleGpuPredecessorDispatchCompletion>,
      std::vector<vk::CommandBuffer> &);
  friend class PreparedSingleGpuPredecessorCohort;
  // The constrained backend may prepare private queued successor bindings
  // while their producer runs. Only its exact covering completion permits
  // publishing them as completed predecessors or authorizing CPU reads.
  friend class TransformerVulkanBackend;
  friend SingleGpuResidentRootAuthority seal_single_gpu_quantized_resident_root(
      std::shared_ptr<const void>, std::uint64_t,
      QuantizedVulkanSourceAuthority, QuantizedVulkanResidentAuthority,
      const std::shared_ptr<VulkanRuntime> &, VulkanBufferSlice, std::string,
      std::uint32_t);
  friend SingleGpuResidentRootAuthority
  seal_single_gpu_grouped_expert_atlas_root(
      std::shared_ptr<const void>, std::uint64_t,
      std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas>,
      SingleGpuGroupedExpertAtlasRootKind, std::string, std::uint32_t);
  friend class SingleGpuRootRequirementAuthority;
  friend class SingleGpuRootManifestAuthority;
  friend class SingleGpuTransformerUnitAuthority;
  friend PreparedSingleGpuTransformerUnit
  prepare_single_gpu_transformer_unit(SingleGpuTransformerUnitPreparation,
                                      const SingleGpuTransformerUnitLimits &);
};

// Retains one predecessor dispatch and its validated publication roots until
// an upper graph either executes it directly or transfers the dispatch into a
// covering submission. The dispatch cannot leave this owner without either a
// synchronous completion or an explicit covering-submission transfer, so a
// request slot cannot strand an unpublished predecessor on fallback.
class PreparedSingleGpuPredecessorCohort {
public:
  PreparedSingleGpuPredecessorCohort() noexcept = default;
  static PreparedSingleGpuPredecessorCohort
  prepare(PreparedSingleGpuFloat32Dispatch dispatch,
          std::span<SingleGpuPredecessorCompletionSpec> members);
  explicit operator bool() const noexcept;
  std::span<const SingleGpuResidentRootAuthority> roots() const noexcept;
  PreparedSingleGpuFloat32Dispatch release_to_covering_submission();
  // Queue the original dispatch while keeping its roots private. Completion
  // consumes this same dispatch; matching compiled adoption remains separate.
  void submit();
  std::vector<SingleGpuResidentRootAuthority> complete_and_seal();
  std::vector<SingleGpuResidentRootAuthority> execute_and_seal();
  // Retires the logical embedding dispatch after an independently submitted
  // compiled program executed its already-recorded physical body.
  std::vector<SingleGpuResidentRootAuthority> seal_after_compiled_completion(
      const VulkanQueueSubmissionIdentity &submission,
      const VulkanQueueCompletionAuthority &completion) noexcept;
  void cancel_before_submission() noexcept;

private:
  PreparedSingleGpuFloat32Dispatch dispatch_;
  std::vector<SingleGpuResidentRootAuthority> roots_;
};

class SingleGpuRootManifestAuthority {
public:
  SingleGpuRootManifestAuthority() noexcept = default;
  static SingleGpuRootManifestAuthority
  issue(std::shared_ptr<const void> model_package_owner,
        std::uint64_t model_package_identity,
        std::vector<SingleGpuHostRootAuthority> inventory);
  explicit operator bool() const noexcept;
  SingleGpuRootManifestAuthority with_immutable_bindings(
      std::vector<SingleGpuImmutableRootBindingSpec> bindings) const;
  // Share fixed, validated bindings from the exact same model inventory;
  // invocation-specific predecessor authority stays with this manifest.
  SingleGpuRootManifestAuthority with_immutable_template(
      const SingleGpuRootManifestAuthority &fixed) const;
  SingleGpuRootManifestAuthority with_predecessor(
      std::string root_key, VulkanBufferSlice destination, RequestId request,
      ModelExecutionUnitIdentity unit, std::uint64_t operation_identity,
      std::uint64_t request_epoch, std::uint64_t storage_generation,
      std::string semantic_role, std::uint32_t representation_revision) const;
  SingleGpuRootRequirementAuthority
  immutable_requirement(const std::string &binding_key) const;
  // Enumerate the validated selected bindings in manifest order, without a
  // second caller-owned list of their keys.
  std::vector<SingleGpuRootRequirementAuthority> immutable_requirements() const;
  SingleGpuRootRequirementAuthority
  predecessor_requirement(const std::string &root_key) const;
  bool authorizes(
      const SingleGpuRootRequirementAuthority &requirement) const noexcept;

private:
  struct Impl;
  explicit SingleGpuRootManifestAuthority(std::shared_ptr<const Impl>) noexcept;
  SingleGpuRootRequirementAuthority
  immutable_requirement_at(std::size_t group_index,
                           std::size_t binding_index) const;
  std::shared_ptr<const Impl> impl_;
};

class SingleGpuHostRootAuthority {
public:
  SingleGpuHostRootAuthority() noexcept = default;
  static SingleGpuHostRootAuthority
  issue(std::shared_ptr<const void> model_package_owner,
        std::uint64_t model_package_identity, std::string root_key,
        std::shared_ptr<const TensorStorage> source_storage,
        std::size_t source_offset_bytes, std::size_t source_size_bytes,
        std::uint64_t generation, std::uint32_t representation_revision);
  static SingleGpuHostRootAuthority
  issue_quantized(std::shared_ptr<const void> model_package_owner,
                  std::uint64_t model_package_identity, std::string root_key,
                  QuantizedVulkanSourceAuthority source,
                  QuantizedVulkanResidentAuthority resident,
                  const std::shared_ptr<VulkanRuntime> &runtime,
                  std::uint32_t representation_revision);
  static SingleGpuHostRootAuthority issue_grouped_expert_atlas(
      std::shared_ptr<const void> model_package_owner,
      std::uint64_t model_package_identity, std::string root_key,
      std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> atlas,
      SingleGpuGroupedExpertAtlasRootKind range_kind,
      std::uint32_t representation_revision);
  explicit operator bool() const noexcept;

private:
  struct Impl;
  explicit SingleGpuHostRootAuthority(std::shared_ptr<const Impl>) noexcept;
  std::shared_ptr<const Impl> impl_;
  friend class SingleGpuRootManifestAuthority;
};

SingleGpuResidentRootAuthority seal_single_gpu_quantized_resident_root(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity, QuantizedVulkanSourceAuthority source,
    QuantizedVulkanResidentAuthority resident,
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanBufferSlice destination, std::string semantic_role,
    std::uint32_t representation_revision);

SingleGpuResidentRootAuthority seal_single_gpu_grouped_expert_atlas_root(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity,
    std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> atlas,
    SingleGpuGroupedExpertAtlasRootKind range_kind, std::string semantic_role,
    std::uint32_t representation_revision);

class SingleGpuRootRequirementAuthority {
public:
  struct Diagnostic {
    SingleGpuResidentRootKind kind =
        SingleGpuResidentRootKind::ImmutableModelTensor;
    std::string semantic_role;
    std::uint64_t destination_storage_identity = 0;
    std::size_t destination_offset_bytes = 0;
    std::size_t destination_size_bytes = 0;
  };

  SingleGpuRootRequirementAuthority() noexcept = default;
  explicit operator bool() const noexcept;
  Diagnostic diagnostic() const;
  std::string provider_mismatch_diagnostic(
      const SingleGpuResidentRootAuthority &resident) const;
  bool authenticates_stage(const VulkanBufferSlice &destination,
                           const std::string &semantic_role,
                           const SingleGpuTransformerUnitIdentity &identity,
                           const VulkanRuntime &runtime) const noexcept;
  bool accepts(const PreparedVulkanTransfer &transfer) const noexcept;
  bool accepts(const SingleGpuResidentRootAuthority &resident) const noexcept;

private:
  struct Impl;
  explicit SingleGpuRootRequirementAuthority(
      std::shared_ptr<const Impl>) noexcept;
  std::shared_ptr<const Impl> impl_;
  friend class SingleGpuResidentRootAuthority;
  friend class SingleGpuRootManifestAuthority;
  friend PreparedSingleGpuTransformerUnit
  prepare_single_gpu_transformer_unit(SingleGpuTransformerUnitPreparation,
                                      const SingleGpuTransformerUnitLimits &);
};

SingleGpuResidentRootAuthority execute_single_gpu_immutable_upload_and_seal(
    PreparedVulkanTransfer transfer, SingleGpuImmutableResidentUploadSpec spec);
// Consumes a transfer completed as part of a larger immutable residency batch
// and publishes the same root authority as the single-transfer helper.
SingleGpuResidentRootAuthority seal_single_gpu_completed_immutable_upload(
    PreparedVulkanTransfer transfer, SingleGpuImmutableResidentUploadSpec spec);
SingleGpuResidentRootAuthority execute_single_gpu_predecessor_dispatch_and_seal(
    PreparedSingleGpuFloat32Dispatch dispatch,
    SingleGpuPredecessorCompletionSpec spec);
// One physical cohort dispatch may publish disjoint row roots only after its
// covering completion. Each logical root retains its own request identity.
std::vector<SingleGpuResidentRootAuthority>
execute_single_gpu_predecessor_cohort_dispatch_and_seal(
    PreparedSingleGpuFloat32Dispatch dispatch,
    std::span<SingleGpuPredecessorCompletionSpec> members);
// Validates/prepares every exact root before one covering submission; no root
// escapes until completion consumes every original dispatch authority.
std::vector<SingleGpuResidentRootAuthority>
execute_single_gpu_predecessor_dispatch_batch_and_seal(
    std::span<SingleGpuPredecessorDispatchCompletion> members,
    std::vector<vk::CommandBuffer> &command_scratch);

struct SingleGpuSelectedGemmPreparation {
  PhysicalGemmReadyBuckets *ready = nullptr;
  SingleGpuGemmSelector *selector = nullptr;
  SchedulerVisibleVulkanTransferAuthority *dependencies = nullptr;
  PhysicalGemmOperation operation;
  PreparedSchedulerVulkanTransferChain dependency_chain;
  PreparedSingleGpuFloat32Dispatch dispatch;
  std::size_t maximum_member_claims = 0;
};

struct SingleGpuSelectedGemmBatchPreparation {
  PhysicalGemmReadyBuckets *ready = nullptr;
  SingleGpuGemmSelector *selector = nullptr;
  SchedulerVisibleVulkanTransferAuthority *dependencies = nullptr;
  std::vector<PhysicalGemmOperation> operations;
  std::vector<PreparedSchedulerVulkanTransferChain> dependency_chains;
  PreparedSingleGpuFloat32Dispatch dispatch;
  std::size_t total_packed_rows = 0;
};

class SingleGpuSelectionCoordinator;
class PreparedSingleGpuTransformerGemm;
PreparedSingleGpuTransformerGemm prepare_single_gpu_selected_transformer_gemm_batch(
    SingleGpuSelectedGemmBatchPreparation,
    SingleGpuSelectionCoordinator &);

// Serializes selector mutation while allowing later GPU submissions to be
// enqueued during an earlier fence wait. Settlement follows queue submission
// order because SingleGpuGemmSelector retires its oldest in-flight round.
class SingleGpuSelectionCoordinator {
public:
  SingleGpuSelectionCoordinator() = default;
  SingleGpuSelectionCoordinator(const SingleGpuSelectionCoordinator &) = delete;
  SingleGpuSelectionCoordinator &
  operator=(const SingleGpuSelectionCoordinator &) = delete;
  SingleGpuGemmSelectorSnapshot
  snapshot(const SingleGpuGemmSelector &selector) noexcept;
  void test_only_hold_submitted_batches(bool hold);
  void test_only_wait_submitted_batches(std::size_t count);

private:
  void test_only_pause_submitted_batch();
  std::uint64_t admit_locked() noexcept;
  void wait_for_settlement_locked(std::unique_lock<std::mutex> &lock,
                                  std::uint64_t ticket) noexcept;
  void settle_locked(std::uint64_t ticket) noexcept;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::uint64_t next_admission_ = 1;
  std::uint64_t next_settlement_ = 1;
  std::mutex test_submitted_batch_mutex_;
  std::condition_variable test_submitted_batch_cv_;
  std::atomic<bool> test_hold_submitted_batches_{false};
  std::size_t test_submitted_batches_blocked_ = 0;

  friend void execute_single_gpu_selected_transformer_gemm_batch(
      SingleGpuSelectedGemmBatchPreparation, SingleGpuSelectionCoordinator &);
  friend class PreparedSingleGpuTransformerGemm;
};

class PreparedSingleGpuTransformerGemm {
public:
  PreparedSingleGpuTransformerGemm() noexcept;
  PreparedSingleGpuTransformerGemm(PreparedSingleGpuFloat32Dispatch direct);
  PreparedSingleGpuTransformerGemm(
      PreparedQuantizedVulkanGemm direct,
      SingleGpuFloat32DispatchObservation stage_observation,
      bool deferred_batch_candidate = false);
  PreparedSingleGpuTransformerGemm(const PreparedSingleGpuTransformerGemm &) =
      delete;
  PreparedSingleGpuTransformerGemm &
  operator=(const PreparedSingleGpuTransformerGemm &) = delete;
  PreparedSingleGpuTransformerGemm(
      PreparedSingleGpuTransformerGemm &&) noexcept;
  PreparedSingleGpuTransformerGemm &
  operator=(PreparedSingleGpuTransformerGemm &&) noexcept;
  ~PreparedSingleGpuTransformerGemm();
  explicit operator bool() const noexcept;
  const VulkanRecordedDispatch &record() const noexcept;
  const SingleGpuFloat32DispatchObservation &observation() const noexcept;
  // Host-side count of physical commands prepared with the current argument
  // shader variant; this does not count GPU-side buffer reads.
  std::size_t invocation_argument_frames() const noexcept;
  bool retains_storage(std::uint64_t storage_identity) const noexcept;
  void suspend_execution_authority() noexcept;
  void resume_execution_authority() noexcept;
  // Resumes this exact physical authority without recording its local primary
  // so the selected phase may encode the command body once into a secondary.
  void resume_execution_authority_for_secondary_recording() noexcept;
  void submit() noexcept;
  void complete() noexcept;
  // Transfer idle physical metadata after every logical consumer has settled.
  // Live, unsupported or already-taken resources return empty without waiting.
  PreparedQuantizedVulkanGemm try_take_reusable_quantized_resources() noexcept;
  void set_transformer_stage(VulkanTransformerStage stage) noexcept;
  void execute_coordinated(
      SingleGpuSelectionCoordinator &selection_coordinator) noexcept;
  // Transfers one already-prepared selected operation to the same retained
  // selected-batch authority used for a complete physical cohort.
  void prepare_selected_singleton_for_retained(
      SingleGpuSelectionCoordinator &selection_coordinator);
  void prepare_selected_batch_for_submission() noexcept;
  void execute_selected_batch_coordinated() noexcept;
  static bool can_retain_quantized_projection(
      const PreparedQuantizedVulkanGemm &projection,
      const std::shared_ptr<VulkanRuntime> &runtime) noexcept;
  static bool can_retain_direct_projection(
      const PreparedSingleGpuFloat32Dispatch &projection,
      const std::shared_ptr<VulkanRuntime> &runtime) noexcept;
  // Executes one compatible logical batch through the same selector admission
  // and ordered-settlement owner used by independently selected layer work.
  static void execute_coordinated_batch(
      std::span<PreparedSingleGpuTransformerGemm> dispatches,
      SingleGpuSelectionCoordinator &selection_coordinator);
  // Forms the existing physical M dispatch from independently prepared
  // members. If physical combination is unavailable, the original members
  // remain executable by the coordinated batch owner.
  static std::optional<PreparedSingleGpuTransformerGemm>
  prepare_coordinated_batch_for_retained(
      std::span<PreparedSingleGpuTransformerGemm> dispatches,
      SingleGpuSelectionCoordinator &selection_coordinator);
  // Retires a decode epilogue whose commands were appended to the covering
  // Transformer evaluation. The covering fence has already established
  // completion, so this consumes operation-local publication without another
  // queue wait or submission.
  // Sampling stages are an ordered alternative to the original argmax and
  // retire under that same covering authority, without their own completion.
  static void
  complete_decode_epilogue(PreparedSingleGpuFloat32Dispatch *embedding,
                           PreparedSingleGpuFloat32Dispatch &final_norm,
                           PreparedSingleGpuTransformerGemm &final_projection,
                           PreparedSingleGpuFloat32Dispatch *softcap,
                           PreparedSingleGpuFloat32Dispatch &argmax,
                           bool replayed_commands,
                           std::span<PreparedSingleGpuFloat32Dispatch> sampling = {}) noexcept;
  // Retires graph-owned current-token architecture work recorded between
  // embedding and the layers. The prefix shares their covering submission
  // and fence; it has no independent completion owner.
  static void
  complete_decode_prefix(std::span<PreparedSingleGpuTransformerGemm> prefix,
                         bool replayed_commands) noexcept;
  // Makes a later projection consume the exact graph-ordered converted bank
  // produced by an earlier projection. It succeeds only for one compatible
  // physical quantized pair before either command has been recorded.
  static bool try_reuse_converted_input(
      PreparedSingleGpuTransformerGemm &producer,
      PreparedSingleGpuTransformerGemm &consumer) noexcept;
  // Cold physical phases use stage-major logical members (one complete cohort
  // per stage). Shared complete-M operations are encoded/submitted once; every
  // logical member still consumes its own canonical completion. The containing
  // retained program owns all bindings until command retirement. These methods
  // neither submit nor wait and are not called on warm command replay.
  static bool retained_cohort_phase_compatible(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width,
      const std::shared_ptr<VulkanRuntime> &runtime) noexcept;
  static void record_retained_cohort_phase(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
      vk::CommandBuffer command);
  // Cold segment preparation appends compute leases to its existing owner.
  // Invoke before opening the primary pool lane; calls retain current copies.
  static std::vector<vk::CommandBuffer> append_retained_cohort_secondaries(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
      std::vector<VulkanRetainedComputeCommand> &secondaries,
      SingleGpuRetainedCommandCache *cache = nullptr,
      std::size_t operation_offset = 0);
  static void record_retained_cohort_calls(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
      vk::CommandBuffer command, std::span<const vk::CommandBuffer> handles);
  // Records compute secondaries before opening the primary's pool access.
  // The caller retains all leases through the primary's covering completion.
  static void record_retained_cohort_secondaries(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
      VulkanCommandBufferLease &primary,
      std::vector<VulkanRetainedComputeCommand> &secondaries,
      std::span<const SingleGpuRetainedCommandBinding> previous,
      SingleGpuRetainedCommandCache *cache = nullptr);
  // A newly prepared logical phase may use an already recorded physical
  // segment only while every sequenced descriptor still matches the device
  // binding that command recorded. The caller owns the matching shape and
  // immutable command generation across this check and adoption.
  static std::optional<std::vector<SingleGpuRetainedCommandBinding>>
  capture_retained_cohort_phase_binding(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime);
  static bool retained_cohort_phase_matches(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::span<const SingleGpuRetainedCommandBinding> bindings,
      std::size_t cohort_width,
      const std::shared_ptr<VulkanRuntime> &runtime) noexcept;
  static void adopt_retained_cohort_phase(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::span<const SingleGpuRetainedCommandBinding> bindings,
      std::size_t cohort_width,
      const std::shared_ptr<VulkanRuntime> &runtime) noexcept;
  static void mark_retained_cohort_phase_submitted(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width,
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  static void complete_retained_cohort_phase(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      const VulkanQueueCompletionAuthority &completion,
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void cancel_before_submission() noexcept;

private:
  friend class SingleGpuTransformerRetainedDecodeCommands;
  friend class PreparedVulkanKvCandidateWrite;
  static std::vector<std::pair<PreparedSingleGpuFloat32Dispatch *,
                               PreparedQuantizedVulkanGemm *>>
  retained_cohort_operations(
      std::span<PreparedSingleGpuTransformerGemm *const> stages,
      std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime);
  // Uses the existing physical operation partition, independently of the
  // covering primary's prefix, attention boundaries and epilogue.
  static std::vector<vk::CommandBuffer> prepare_retained_compute_secondaries(
      std::span<const std::pair<PreparedSingleGpuFloat32Dispatch *,
                                PreparedQuantizedVulkanGemm *>> operations,
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::vector<VulkanRetainedComputeCommand> &secondaries,
      std::span<const SingleGpuRetainedCommandBinding> previous,
      SingleGpuRetainedCommandCache *cache = nullptr,
      std::size_t operation_offset = 0);
  static std::pair<PreparedSingleGpuFloat32Dispatch *,
                   PreparedQuantizedVulkanGemm *>
  physical_dispatch(PreparedSingleGpuTransformerGemm &) noexcept;
  template <class MemberAt, class Visit>
  static void visit_physical_cohort_stage(std::size_t cohort_width,
                                          const MemberAt &member_at,
                                          const Visit &visit);
  using SubmittedContinuation =
      VulkanQueueCompletionAuthority (*)(void *) noexcept;
  using CompletedContinuation =
      void (*)(void *, const VulkanQueueCompletionAuthority &) noexcept;
  struct SequenceContinuations {
    SubmittedContinuation after_submit = nullptr;
    SubmittedContinuation fallback_after_submit = nullptr;
    CompletedContinuation after_completion = nullptr;
    void *context = nullptr;
  };
  struct Impl;
  explicit PreparedSingleGpuTransformerGemm(std::unique_ptr<Impl>) noexcept;
  std::unique_ptr<Impl> impl_;
  static void execute_batch(
      std::span<PreparedSingleGpuTransformerGemm *> dispatches,
      std::vector<PreparedSingleGpuFloat32Dispatch *> &float32_scratch,
      std::vector<vk::CommandBuffer> &command_scratch,
      std::vector<SchedulerVulkanComputeClaim> &claim_scratch,
      SingleGpuExecutionAuthority *batch_execution,
      SingleGpuSelectionCoordinator *selection_coordinator) noexcept;
  static void execute_sequence(
      std::span<PreparedSingleGpuTransformerGemm> dispatches,
      std::vector<PreparedSingleGpuFloat32Dispatch *> &dispatch_scratch,
      std::vector<vk::CommandBuffer> &command_scratch,
      SingleGpuSelectionCoordinator *selection_coordinator,
      SequenceContinuations continuations) noexcept;
  struct TransformerLayerComposition {
    std::span<PreparedSingleGpuTransformerGemm> dispatches;
    std::size_t pre_attention_dispatches = 0;
    PreparedTransformerAttentionProvider *attention_provider = nullptr;
    bool compiled_prefill = false;
    bool observe_cpu = true;
  };
  // Records an ordered set of independently owned resident layers under one
  // final Vulkan fence. Every member is preflighted before any lifecycle is
  // mutated, while completion and logical publication remain per-layer.
  // Optional sampling stages follow the epilogue in this same recorded body;
  // they share readiness, cached-command adoption and submission ownership.
  static bool try_submit_transformer_evaluation(
      std::span<TransformerLayerComposition> layers,
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::vector<vk::CommandBuffer> &command_scratch,
      VulkanQueueSubmissionIdentity &submission,
      SingleGpuTransformerEvaluationCommandScratch *evaluation_command =
          nullptr,
      std::size_t cohort_width = 0, bool decode_cohort = false,
      PreparedSingleGpuFloat32Dispatch *embedding = nullptr,
      PreparedSingleGpuFloat32Dispatch *final_norm = nullptr,
      PreparedSingleGpuTransformerGemm *final_projection = nullptr,
      PreparedSingleGpuFloat32Dispatch *softcap = nullptr,
      PreparedSingleGpuFloat32Dispatch *argmax = nullptr,
      SingleGpuTransformerRetainedDecodeCommands *retained_commands = nullptr,
      std::span<PreparedSingleGpuTransformerGemm> decode_prefix = {},
      std::span<const std::byte>
          compiled_root_addresses = {},
      std::span<PreparedSingleGpuFloat32Dispatch> sampling = {}) noexcept;
  // Queues one dependency-ordered resident layer around its existing
  // attention provider through the common evaluation composition owner.
  static bool try_submit_transformer_layer(
      std::span<PreparedSingleGpuTransformerGemm> dispatches,
      std::size_t pre_attention_dispatches,
      PreparedTransformerAttentionProvider &attention_provider,
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::vector<vk::CommandBuffer> &command_scratch,
      VulkanQueueSubmissionIdentity &submission,
      SingleGpuCompiledDecodeAttention *compiled_prefill = nullptr,
      const TensorHandle *compiled_prefill_parameters = nullptr,
      SingleGpuTransformerEvaluationCommandScratch *compiled_command = nullptr)
      noexcept;
  // Consumes the operation-local completion states proven by the layer's one
  // covering fence; this function never waits on the device.
  static void complete_transformer_layer(
      std::span<PreparedSingleGpuTransformerGemm> dispatches,
      const VulkanQueueCompletionAuthority &completion,
      const VulkanQueueSubmissionIdentity &submission,
      bool replayed_commands) noexcept;
  static bool try_execute_phase_batch(
      std::span<PreparedSingleGpuTransformerGemm *> dispatches,
      std::size_t member_count,
      std::vector<PreparedSingleGpuFloat32Dispatch *> &member_scratch,
      std::vector<PreparedSingleGpuFloat32Dispatch *> &phase_scratch,
      std::vector<vk::CommandBuffer> &command_scratch,
      std::vector<SchedulerVulkanComputeClaim> &claim_scratch,
      std::span<SingleGpuExecutionAuthority *> batch_executions,
      std::vector<std::uint8_t> &selected_stage_scratch,
      SingleGpuSelectionCoordinator *selection_coordinator,
      SequenceContinuations continuations,
      SingleGpuSecondaryCommandBatchScratch *secondary_commands = nullptr,
      SingleGpuPhaseCommandRecordingExecutor *recording_executor = nullptr,
      SingleGpuPostAttentionQuantizedBatchScratch *post_attention_scratch =
          nullptr) noexcept;
  static bool has_quantized_batch_candidates(
      std::span<PreparedSingleGpuTransformerGemm *> dispatches) noexcept;
  static void form_quantized_batch(
      std::span<PreparedSingleGpuTransformerGemm *> dispatches,
      const SingleGpuPostAttentionQuantizedBatchScratch &scratch) noexcept;
  // Replaces one compatible same-stage cohort of logical elementwise
  // dispatches with one physical packed dispatch while retaining each
  // logical handle for request-local completion and cancellation.
  static bool try_form_direct_batch(
      std::span<PreparedSingleGpuTransformerGemm *> dispatches,
      bool resume_members) noexcept;
  // Composes already dependency-ordered direct commands without taking over
  // their individual publication or cancellation state.
  template <class DispatchAt>
  static bool
  try_execute_composed_commands(std::size_t dispatch_count,
                                DispatchAt &&dispatch_at,
                                std::vector<vk::CommandBuffer> &command_scratch,
                                SequenceContinuations continuations) noexcept;
  template <class DispatchAt>
  static bool try_execute_secondary_composed_commands(
      std::size_t dispatch_count, DispatchAt &&dispatch_at,
      SingleGpuSecondaryCommandBatchScratch &secondary_scratch,
      SingleGpuPhaseCommandRecordingExecutor &recording_executor,
      SequenceContinuations continuations) noexcept;
  friend class SingleGpuTransformerUnitAuthority;
  friend struct SingleGpuTransformerPhaseTestPeer;
  friend PreparedSingleGpuTransformerGemm
      prepare_single_gpu_selected_transformer_gemm(
          SingleGpuSelectedGemmPreparation);
  friend PreparedSingleGpuTransformerGemm
      prepare_single_gpu_selected_transformer_gemm_batch(
          SingleGpuSelectedGemmBatchPreparation,
          SingleGpuSelectionCoordinator &);
  friend std::vector<PreparedSingleGpuTransformerGemm>
      prepare_single_gpu_quantized_transformer_batch(
          PreparedQuantizedVulkanGemm, std::vector<VulkanRecordedDispatch>,
          std::vector<SingleGpuFloat32DispatchObservation>);
  friend std::vector<PreparedSingleGpuTransformerGemm>
      prepare_single_gpu_float32_transformer_batch(
          PreparedSingleGpuFloat32Dispatch,
          std::vector<VulkanDispatchCorrelation>,
          std::vector<SingleGpuFloat32DispatchObservation>);
};

PreparedSingleGpuTransformerGemm prepare_single_gpu_selected_transformer_gemm(
    SingleGpuSelectedGemmPreparation preparation);

// Executes one already-prepared complete-M Float32/BF16 batch while the common
// coordinator exclusively owns selector publication and ordered settlement.
void execute_single_gpu_selected_transformer_gemm_batch(
    SingleGpuSelectedGemmBatchPreparation preparation,
    SingleGpuSelectionCoordinator &selection_coordinator);

// Splits one already-prepared complete-M quantized operation into logical
// Transformer-stage handles without duplicating its physical execution.
std::vector<PreparedSingleGpuTransformerGemm>
prepare_single_gpu_quantized_transformer_batch(
    PreparedQuantizedVulkanGemm physical,
    std::vector<VulkanRecordedDispatch> records,
    std::vector<SingleGpuFloat32DispatchObservation> observations);

// Splits one directly prepared complete-M Float32 operation into logical
// Transformer-stage handles without constructing request-private dispatches.
// M may be one: the completed decode graph deliberately preserves this owner
// and settlement path when a frontier is temporarily fragmented.
std::vector<PreparedSingleGpuTransformerGemm>
prepare_single_gpu_float32_transformer_batch(
    PreparedSingleGpuFloat32Dispatch physical,
    std::vector<VulkanDispatchCorrelation> correlations,
    std::vector<SingleGpuFloat32DispatchObservation> observations);

struct SingleGpuTransformerUnitLimits {
  std::size_t in_flight_units = 0;
  std::size_t rows = 0;
  std::size_t hidden_width = 0;
  std::size_t query_heads = 0;
  std::size_t kv_heads = 0;
  std::size_t key_head_dimension = 0;
  std::size_t value_head_dimension = 0;
  std::size_t ffn_width = 0;
  std::size_t positions = 0;
  SingleGpuTransformerUnitResources resources;
};

// Owns one bounded phase primary and its retained secondary commands. The
// backend may publish its already-configured tasks to the common Runnable
// runtime, while this owner alone validates the phase-local completion join.
class SingleGpuSecondaryCommandBatchScratch {
public:
  SingleGpuSecondaryCommandBatchScratch(std::shared_ptr<VulkanRuntime> runtime,
                                        std::size_t command_capacity,
                                        std::size_t recording_lane_count);
  SingleGpuSecondaryCommandBatchScratch(
      SingleGpuSecondaryCommandBatchScratch &&) noexcept;
  SingleGpuSecondaryCommandBatchScratch &
  operator=(SingleGpuSecondaryCommandBatchScratch &&) noexcept;
  SingleGpuSecondaryCommandBatchScratch(
      const SingleGpuSecondaryCommandBatchScratch &) = delete;
  SingleGpuSecondaryCommandBatchScratch &
  operator=(const SingleGpuSecondaryCommandBatchScratch &) = delete;
  ~SingleGpuSecondaryCommandBatchScratch();

  std::size_t task_count() const noexcept;
  std::uint64_t generation() const noexcept;
  std::uint64_t stage_recordings() const noexcept;
  std::uint64_t primary_recordings() const noexcept;
  std::uint64_t submissions() const noexcept;
  // Executes one exact configured task. Multiple common-runtime workers may
  // call this concurrently with distinct indices for the same generation.
  void record_task(std::size_t index, std::uint64_t generation) noexcept;
  // Waits for the bounded phase-local recording join and fails closed when any
  // configured task did not become executable exactly once.
  void wait_until_recorded(std::uint64_t generation) noexcept;

private:
  using RecordBody = void (*)(void *, vk::CommandBuffer) noexcept;
  void begin(std::size_t task_count) noexcept;
  void configure_task(std::size_t index, void *context,
                      RecordBody record) noexcept;
  vk::CommandBuffer record_primary() noexcept;
  void mark_submitted() noexcept;
  void mark_settled() noexcept;

  class Impl;
  std::unique_ptr<Impl> impl_;
  friend class PreparedSingleGpuTransformerGemm;
};

// Resolves the reusable physical layer scratch from the selected unit bounds.
// The backend supplies semantic concurrency; this owner derives all vector and
// optional secondary-command capacities used by acquisition.
class SingleGpuLayerBatchResourcePlan {
public:
  SingleGpuLayerBatchResourcePlan(std::size_t members,
                                  const SingleGpuTransformerUnitResources &unit,
                                  std::size_t selected_stages,
                                  std::size_t recording_lanes);
  std::size_t members() const noexcept { return members_; }
  std::size_t transfers() const noexcept { return transfers_; }
  std::size_t phase_stages() const noexcept { return phase_stages_; }
  std::size_t phase_commands() const noexcept { return phase_commands_; }
  std::size_t commands() const noexcept { return commands_; }
  std::size_t selected_stages() const noexcept { return selected_stages_; }
  std::size_t recording_lanes() const noexcept { return recording_lanes_; }
  std::size_t secondary_command_buffers(bool enabled) const noexcept {
    return enabled ? phase_commands_ : 0;
  }
  std::size_t primary_command_buffers(bool enabled) const noexcept {
    return enabled ? 1 : 0;
  }

private:
  std::size_t members_;
  std::size_t transfers_;
  std::size_t phase_stages_;
  std::size_t phase_commands_;
  std::size_t commands_;
  std::size_t selected_stages_;
  std::size_t recording_lanes_;
};

// Retained by the claiming backend slot until all covering executions settle.
// Scratch-bank leases stay with that backend; these are only the common
// physical command, claim and phase-execution resources.
class SingleGpuLayerBatchResources {
public:
  SingleGpuLayerBatchResources(
      SchedulerVisibleVulkanTransferAuthority &dependencies,
      const std::shared_ptr<VulkanRuntime> &runtime,
      const SingleGpuLayerBatchResourcePlan &plan, bool secondary_commands);
  std::vector<PreparedSingleGpuTransformerGemm *> dispatches;
  std::vector<PreparedSingleGpuFloat32Dispatch *> float32_dispatches;
  std::vector<PreparedSingleGpuFloat32Dispatch *> phase_float32_dispatches;
  std::vector<PreparedVulkanTransfer *> transfer_dispatches;
  std::vector<vk::CommandBuffer> commands;
  std::vector<SchedulerVulkanComputeClaim> claims;
  std::vector<SingleGpuTransformerUnitAuthority *> authorities;
  std::vector<std::uint64_t> cancelled_before;
  std::vector<std::uint8_t> selected_stages;
  std::vector<std::unique_ptr<SingleGpuExecutionAuthority>>
      phase_execution_storage;
  std::vector<SingleGpuExecutionAuthority *> phase_executions;
  SingleGpuExecutionAuthority execution;
  std::unique_ptr<SingleGpuSecondaryCommandBatchScratch> secondary_commands;
};

// Owns one mutable primary and covering fence for an ordered evaluation.
// Individual operation owners retain descriptors, buffers, observations,
// publication, and cancellation through their shared covering fence.
// An adopted input dispatch belongs to this same command generation until its
// covering completion, including early command-generation recycling.
class SingleGpuTransformerEvaluationCommandScratch {
public:
  explicit SingleGpuTransformerEvaluationCommandScratch(
      std::shared_ptr<VulkanRuntime> runtime);
  SingleGpuTransformerEvaluationCommandScratch(
      SingleGpuTransformerEvaluationCommandScratch &&) noexcept;
  SingleGpuTransformerEvaluationCommandScratch &
  operator=(SingleGpuTransformerEvaluationCommandScratch &&) noexcept;
  SingleGpuTransformerEvaluationCommandScratch(
      const SingleGpuTransformerEvaluationCommandScratch &) = delete;
  SingleGpuTransformerEvaluationCommandScratch &
  operator=(const SingleGpuTransformerEvaluationCommandScratch &) = delete;
  ~SingleGpuTransformerEvaluationCommandScratch();
  VulkanQueueSubmissionIdentity submitted_queue_identity() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
  friend class PreparedSingleGpuTransformerGemm;
  friend class SingleGpuTransformerUnitAuthority;
};

// Geometry and optional diagnostic queries resolve before the command owner
// acquires anything. GPU attention uses one whole-token primary; CPU attention
// needs one segment on either side of each host dependency. Both serialize
// submissions through one covering fence; unresolved programs own no commands.
class SingleGpuRetainedDecodeCommandLayout {
public:
  static SingleGpuRetainedDecodeCommandLayout
  resolve(std::size_t layers, bool diagnostic_timestamps);
  static SingleGpuRetainedDecodeCommandLayout
  resolve_layer_span(std::size_t layers, bool diagnostic_timestamps);
  static SingleGpuRetainedDecodeCommandLayout resolve_standalone_ingress();
  static SingleGpuRetainedDecodeCommandLayout
  resolve_cpu_attention(std::size_t layers);
  static SingleGpuRetainedDecodeCommandLayout
  resolve_gpu_segments(std::size_t layers);
  std::size_t cpu_attention_primaries() const noexcept {
    return cpu_attention_primaries_;
  }

  std::size_t whole_primaries() const noexcept { return whole_primaries_; }
  std::size_t prefix_primaries() const noexcept { return prefix_primaries_; }
  std::size_t fences() const noexcept { return fences_; }
  std::uint32_t timestamp_queries() const noexcept {
    return timestamp_queries_;
  }
  // Broad traversal points precede optional per-layer compiled-attention
  // points in this primary-owned pool. Optional points never move its ends.
  std::uint32_t program_timestamp_queries() const noexcept {
    return program_timestamp_queries_;
  }
  std::uint32_t attention_phase_query_base(std::size_t layer) const;

private:
  SingleGpuRetainedDecodeCommandLayout() = default;
  std::size_t whole_primaries_ = 1;
  std::size_t prefix_primaries_ = 0;
  std::size_t cpu_attention_primaries_ = 0;
  std::size_t fences_ = 1;
  std::uint32_t timestamp_queries_ = 0;
  std::uint32_t program_timestamp_queries_ = 0;
};

// Owns the complete selected command inventory. Planning and acquisition use
// the same resolved layout, while the containing retained program owns exact
// submission/settlement. Destruction follows its existing drained lifetime.
class SingleGpuRetainedDecodeCommandResources {
public:
  SingleGpuRetainedDecodeCommandResources(
      std::shared_ptr<VulkanRuntime> runtime,
      SingleGpuRetainedDecodeCommandLayout layout);
  const SingleGpuRetainedDecodeCommandLayout &layout() const noexcept {
    return layout_;
  }

private:
  // Device/query-pool parents outlive every lease and diagnostic resource.
  std::shared_ptr<VulkanRuntime> runtime_;
  SingleGpuRetainedDecodeCommandLayout layout_;
  VulkanCommandBufferLease whole_evaluation_command;
  VulkanCommandBufferLease prefix_evaluation_command;
  // Ingress/finalization compute shares this entry primary's completion.
  std::vector<VulkanRetainedComputeCommand> prefix_compute_commands;
  // Whole/local compute secondaries share the unchanged body completion.
  std::vector<VulkanRetainedComputeCommand> body_compute_commands;
  void mark_body_submitted() noexcept;
  void mark_body_settled() noexcept;
  void mark_prefix_submitted() noexcept;
  void mark_prefix_settled() noexcept;
  std::vector<VulkanCommandBufferLease> cpu_attention_commands;
  VulkanFenceLease whole_evaluation_fence;
  vk::UniqueQueryPool diagnostic_queries;
  std::uint32_t diagnostic_query_count = 0;
  std::uint32_t diagnostic_timestamp_valid_bits = 0;
  float diagnostic_timestamp_period = 0.0F;
  friend class SingleGpuTransformerRetainedDecodeCommands;
  friend class PreparedSingleGpuTransformerGemm;
  friend class SingleGpuTransformerUnitAuthority;
};

// A retained compute command is selected by physical work, never by the
// requests or fixed KV pages occupying its rows on a particular invocation.
enum class SingleGpuRetainedSegmentPhase {
  PreAttention,
  ResidentAttention,
  PostAttention,
};

struct SingleGpuRetainedSegmentShape {
  std::uint64_t model_instance = 0;
  std::size_t layer = 0;
  SingleGpuRetainedSegmentPhase phase =
      SingleGpuRetainedSegmentPhase::PreAttention;
  std::size_t rows = 0;
  TensorDType dtype = TensorDType::Float32;
  ComputationMode mode = ComputationMode::Performance;
  std::uint64_t storage_signature = 0;
  std::uint64_t kernel_signature = 0;
  std::size_t attention_page_tiles = 0;
  std::size_t attention_reduction_tiles = 0;
  std::size_t page_input_bytes = 0;

  bool operator==(const SingleGpuRetainedSegmentShape &) const = default;
};

// The row map is execution data. Page input bytes use the selected attention
// representation; the attention owner defines and validates their format.
struct SingleGpuRetainedSegmentRow {
  std::uint64_t request = 0;
  std::uint64_t request_epoch = 0;
  std::uint32_t source_row = 0;
  std::uint32_t destination_row = 0;
  std::int32_t position = 0;
  std::uint32_t page_begin = 0;
  std::uint32_t page_count = 0;
  std::uint32_t cpu_attention = 0;
};

// One selected inventory owns a bounded number of shared activation and
// metadata banks. Templates retain only bank-specific command bindings; the
// execution lease controls mutable contents through exact GPU last use.
class SingleGpuRetainedSegmentBankPool final {
  class Impl;

public:
  struct Geometry {
    std::size_t banks = 0;
    std::size_t maximum_rows = 0;
    std::size_t activation_bytes = 0;
    std::size_t page_input_bytes = 0;
  };
  class MetadataPlan {
  public:
    MetadataPlan(std::size_t maximum_rows, std::size_t page_input_bytes);
    std::size_t payload_bytes() const;
    std::array<VulkanBufferAllocationRequirement, 2>
    allocation_requirements(const VulkanRuntime &runtime) const;
    std::array<VulkanDeviceBuffer, 2> allocate(VulkanRuntime &runtime) const;
    std::size_t row_bytes() const noexcept { return bytes_[0]; }
    std::size_t page_bytes() const noexcept { return bytes_[1]; }

  private:
    std::array<std::size_t, 2> bytes_;
  };
  // One row buffer and one mapped page buffer back every cyclic workspace
  // start. Each bank receives disjoint, descriptor-aligned slices.
  class MetadataAtlas {
  public:
    MetadataAtlas(std::shared_ptr<VulkanRuntime> runtime,
                  std::size_t maximum_rows, std::size_t page_input_bytes,
                  std::size_t bank_count,
                  const MetadataAtlas *quiescent_source = nullptr);
    static std::array<VulkanBufferAllocationRequirement, 2>
    allocation_requirements(const VulkanRuntime &runtime,
                            std::size_t maximum_rows,
                            std::size_t page_input_bytes,
                            std::size_t bank_count,
                            const MetadataAtlas *quiescent_source = nullptr);
    std::array<VulkanBufferSlice, 2> slices(std::size_t bank) const;
    std::size_t bank_count() const noexcept { return bank_count_; }

  private:
    std::shared_ptr<VulkanRuntime> runtime_;
    std::array<std::shared_ptr<TensorStorage>, 2> buffers_;
    std::array<std::size_t, 2> strides_{};
    std::array<std::size_t, 2> bytes_{};
    std::size_t bank_count_ = 0;
  };
  class Lease {
  public:
    Lease(Lease &&) noexcept;
    Lease &operator=(Lease &&) noexcept;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease();
    std::size_t bank_index() const noexcept { return bank_; }
    std::size_t rows() const noexcept { return rows_; }
    // Borrows carried activation storage under this execution's lease.
    VulkanDeviceBuffer activation() const;
    // Cold lowerers bind these stable mapped inputs before command recording;
    // stage() changes only their contents after the exact last reader retires.
    VulkanBufferSlice row_metadata() const;
    VulkanBufferSlice page_inputs() const;
    void stage(std::span<const SingleGpuRetainedSegmentRow> rows,
               std::span<const std::byte> pages,
               std::span<const std::shared_ptr<const VulkanKvPhysicalPage>>
                   page_views = {});
    // Generates invocation-specific D2D regions; the transfer owner records
    // and submits these outside the immutable compute segment.
    std::vector<vk::BufferCopy> gather_regions(std::size_t bytes_per_row,
                                               std::size_t source_bytes) const;
    std::vector<vk::BufferCopy>
    scatter_regions(std::size_t bytes_per_row,
                    std::size_t destination_bytes) const;

  private:
    Lease(std::shared_ptr<Impl> owner, std::size_t bank,
          std::uint64_t generation) noexcept;
    void release() noexcept;
    bool try_mark_submitted() noexcept;
    std::shared_ptr<Impl> owner_;
    std::size_t bank_ = 0;
    std::size_t rows_ = 0;
    std::size_t page_bytes_ = 0;
    std::uint64_t generation_ = 0;
    std::vector<SingleGpuRetainedSegmentRow> staged_rows_;
    std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> page_views_;
    friend class SingleGpuRetainedSegmentBankPool;
    friend class SingleGpuTransformerRetainedDecodeCommands;
  };

  SingleGpuRetainedSegmentBankPool(std::shared_ptr<VulkanRuntime> runtime,
                                   Geometry geometry);
  // Reuse one already-owned canonical workspace buffer per bank. This pool
  // retains the handles and owns only row/page metadata plus bank leases.
  SingleGpuRetainedSegmentBankPool(
      std::shared_ptr<VulkanRuntime> runtime, Geometry geometry,
      std::span<const VulkanDeviceBuffer> activation_buffers);
  SingleGpuRetainedSegmentBankPool(
      std::shared_ptr<VulkanRuntime> runtime, Geometry geometry,
      std::span<const VulkanDeviceBuffer> activation_buffers,
      std::span<const std::array<VulkanBufferSlice, 2>> metadata_slices);
  Lease acquire();
  std::size_t bank_count() const noexcept;
  std::size_t maximum_rows() const noexcept;

private:
  VulkanDeviceBuffer activation(std::size_t bank) const;
  VulkanBufferSlice row_metadata(std::size_t bank) const;
  VulkanBufferSlice page_inputs(std::size_t bank) const;
  std::shared_ptr<Impl> impl_;
  friend class SingleGpuTransformerRetainedDecodeCommands;
};

// Owns one graph generation and acquires its command resources only after
// cold compilation starts recording validated physical bindings. Warm execution
// uses immutable whole-token or CPU-boundary segments and one covering fence.
class SingleGpuTransformerRetainedDecodeCommands {
  class Impl;

public:
  SingleGpuTransformerRetainedDecodeCommands(
      std::shared_ptr<VulkanRuntime> runtime, std::size_t layer_count,
      std::shared_ptr<SingleGpuRetainedCommandCache> cache = {},
      std::span<const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache>>
          attention_caches = {});
  SingleGpuTransformerRetainedDecodeCommands(
      SingleGpuTransformerRetainedDecodeCommands &&) noexcept;
  SingleGpuTransformerRetainedDecodeCommands &
  operator=(SingleGpuTransformerRetainedDecodeCommands &&) noexcept;
  SingleGpuTransformerRetainedDecodeCommands(
      const SingleGpuTransformerRetainedDecodeCommands &) = delete;
  SingleGpuTransformerRetainedDecodeCommands &
  operator=(const SingleGpuTransformerRetainedDecodeCommands &) = delete;
  ~SingleGpuTransformerRetainedDecodeCommands();

  static SingleGpuTransformerRetainedDecodeCommands
  for_cpu_attention(std::shared_ptr<VulkanRuntime> runtime, std::size_t layers);
  static SingleGpuTransformerRetainedDecodeCommands
  for_gpu_segments(std::shared_ptr<VulkanRuntime> runtime, std::size_t layers);
  static SingleGpuTransformerRetainedDecodeCommands
  for_layer_span(std::shared_ptr<VulkanRuntime> runtime, std::size_t layers,
                 std::shared_ptr<SingleGpuRetainedCommandCache> cache = {},
                 std::span<const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache>>
                     attention_caches = {});
  static SingleGpuTransformerRetainedDecodeCommands
  for_standalone_ingress(std::shared_ptr<VulkanRuntime> runtime,
                         std::shared_ptr<SingleGpuRetainedCommandCache> cache = {});
  static SingleGpuTransformerRetainedDecodeCommands
  for_standalone_finalization(
      std::shared_ptr<VulkanRuntime> runtime,
      std::shared_ptr<SingleGpuRetainedCommandCache> cache = {});
  // The physical operation owner supplies preprepared lowerers to the encoder.
  // It is called once per bank for each new shape and must bind the provided
  // immutable bank buffers; pipeline preparation must precede recording.
  // Varying transfer offsets/sizes are recorded outside these compute commands.
  bool record_gpu_segment(
      const SingleGpuRetainedSegmentShape &shape,
      std::shared_ptr<SingleGpuRetainedSegmentBankPool> banks,
      const std::function<void(vk::CommandBuffer, VulkanDeviceBuffer,
                               VulkanBufferSlice, VulkanBufferSlice)>
          &encode,
      const std::function<void(std::vector<VulkanRetainedComputeCommand> &)> &prepare = {});
  bool
  has_gpu_segment(const SingleGpuRetainedSegmentShape &shape) const noexcept;
  // Invokes the physical compiler's encoder immediately, once per segment.
  // The enclosing program retains every borrowed binding through retirement.
  void record_cpu_attention_segment(
      std::size_t segment,
      const std::function<void(vk::CommandBuffer)> &encode,
      const std::function<void(std::vector<VulkanRetainedComputeCommand> &)> &prepare = {});
  bool has_recorded_cpu_attention_segments() const noexcept;

  struct CompletedExecution {
    VulkanQueueSubmissionIdentity submission;
    VulkanQueueCompletionAuthority completion;
    CompiledProgramCompletionAuthority settlement;
  };

  // Borrows a submitted generation under its existing slot execution lease.
  // It must settle before commands, descriptors or workspace can retire;
  // moving transfers that obligation without moving a backend lock or thread.
  class PendingExecution {
  public:
    PendingExecution(PendingExecution &&other) noexcept;
    PendingExecution &operator=(PendingExecution &&) = delete;
    PendingExecution(const PendingExecution &) = delete;
    PendingExecution &operator=(const PendingExecution &) = delete;
    ~PendingExecution();
    const CompiledProgramSubmissionIdentity &identity() const noexcept {
      return identity_;
    }
    const VulkanQueueSubmissionIdentity &submission() const noexcept;
    CompletedExecution complete();

  private:
    PendingExecution(Impl &impl, std::size_t request_count,
                     CompiledProgramSubmissionIdentity identity,
                     VulkanCommandBufferLease &command,
                     std::size_t covered_layers,
                     VulkanFenceLease submission_fence) noexcept;
    Impl *impl_;
    VulkanCommandBufferLease *command_;
    VulkanCommandBufferLease *prefix_command_ = nullptr;
    // Current host-bridge copies surround the retained compute body and share
    // its one submission/fence; pooled command leases drain with that fence.
    std::array<VulkanCommandBufferLease, 2> transfer_commands_;
    std::size_t covered_layers_;
    std::size_t request_count_;
    CompiledProgramSubmissionIdentity identity_;
    VulkanFenceLease submission_fence_;
    // Warm ingress operations retain current source/bank owners until this
    // exact covering primary has completed, without another submission.
    std::vector<PreparedSingleGpuFloat32Dispatch> prefix_;
    std::vector<PreparedSingleGpuTransformerGemm> finalization_;
    std::function<void()> after_complete_;
    friend class SingleGpuTransformerRetainedDecodeCommands;
  };

  // Submits only the immutable whole-token primary. The returned phase owns
  // exact completion, without reconstructing logical per-layer providers.
  PendingExecution submit_recorded_whole_token(std::size_t request_count,
                                               std::size_t layer_count);
  bool has_recorded_whole_token() const noexcept;
  bool has_pending_execution() const noexcept;
  bool covers_attention_token_end(std::size_t token_end) const noexcept;
  bool has_recorded_layer_span() const noexcept;
  PendingExecution submit_recorded_layer_span(std::size_t request_count,
      std::size_t layer_count,
      std::vector<PreparedSingleGpuFloat32Dispatch> prefix = {},
      std::span<PreparedVulkanTransfer *> downloads = {});
  // Selected/CPU-boundary ingress reuses the same immutable prefix recording
  // without a layer body; current token upload remains a separate boundary.
  PendingExecution submit_recorded_prefix_only(
      std::vector<PreparedSingleGpuFloat32Dispatch> prefix,
      bool *reused = nullptr);
  bool can_submit_recorded_prefix_only(
      std::span<const PreparedSingleGpuFloat32Dispatch> prefix) const noexcept;
  PendingExecution submit_recorded_standalone_sequence(
      std::vector<PreparedSingleGpuTransformerGemm> stages,
      bool *reused = nullptr,
      std::span<PreparedVulkanTransfer *> uploads = {},
      std::span<PreparedVulkanTransfer *> downloads = {});
  PendingExecution
  submit_recorded_cpu_attention_segment(std::size_t segment,
                                        std::size_t request_count);
  PendingExecution
  submit_recorded_gpu_segment(const SingleGpuRetainedSegmentShape &shape,
                              SingleGpuRetainedSegmentBankPool::Lease &bank,
                              std::size_t request_count);

  // The parent retains these stable bindings/providers under its existing
  // execution lease until the complete CPU/GPU invocation settles. Providers
  // exclusively borrow their producer for this invocation; member CPU groups
  // are admitted and settled serially through the existing completion owner.
  struct CpuAttentionLayer {
    std::span<RetainedVulkanTransferProgram> inputs;
    std::span<RetainedVulkanTransferProgram> outputs;
    std::span<PreparedTransformerAttentionProvider> providers;
  };
  struct CpuAttentionColdPhase {
    std::size_t segment = 0;
    std::span<PreparedSingleGpuTransformerGemm *const> dispatches;
    std::size_t cohort_width = 0;
  };
  class PendingCpuAttentionExecution {
  public:
    PendingCpuAttentionExecution(PendingCpuAttentionExecution &&) noexcept;
    PendingCpuAttentionExecution &
    operator=(PendingCpuAttentionExecution &&) = delete;
    PendingCpuAttentionExecution(const PendingCpuAttentionExecution &) = delete;
    PendingCpuAttentionExecution &
    operator=(const PendingCpuAttentionExecution &) = delete;
    ~PendingCpuAttentionExecution();
    const CompiledProgramSubmissionIdentity &identity() const noexcept;
    CompletedExecution complete();

  private:
    class State;
    explicit PendingCpuAttentionExecution(std::unique_ptr<State>) noexcept;
    std::unique_ptr<State> state_;
    friend class SingleGpuTransformerRetainedDecodeCommands;
  };
  // Submit segment zero now; completion executes the remaining retained
  // schedule using canonical CPU and transfer settlement. Cold phases settle
  // logical prepared operations once; warm calls omit that retired inventory.
  PendingCpuAttentionExecution submit_cpu_attention_decode(
      std::span<const CpuAttentionLayer> layers, std::size_t request_count,
      std::span<const CpuAttentionColdPhase> cold_phases = {});

private:
  SingleGpuTransformerRetainedDecodeCommands(
      std::shared_ptr<VulkanRuntime> runtime, std::size_t layers,
      bool cpu_attention, bool gpu_segments = false,
      bool separate_prefix = false);
  static PendingExecution
  submit_recorded_command(Impl &impl, VulkanCommandBufferLease &command,
                          std::size_t request_count,
                          std::size_t covered_layers,
                          VulkanCommandBufferLease *prefix = nullptr,
                          std::span<PreparedVulkanTransfer *> uploads = {},
                          std::span<PreparedVulkanTransfer *> downloads = {});
  void record_prefix(std::span<PreparedSingleGpuFloat32Dispatch *const> prefix);
  // The typed layer compiler retains body resources and supplies its phase
  // timestamps. This is not an arbitrary public command-recording callback.
  void record_layer_span(
      std::span<PreparedSingleGpuFloat32Dispatch *const> prefix,
      const std::function<void(vk::CommandBuffer)> &encode_body);
  PendingExecution submit_recorded_evaluation(std::size_t request_count,
      std::size_t layer_count, bool whole_token,
      std::span<PreparedVulkanTransfer *> downloads = {});
  std::unique_ptr<Impl> impl_;
  friend class PreparedSingleGpuTransformerGemm;
  friend class SingleGpuTransformerUnitAuthority;
  friend struct VulkanDispatchTestPeer;
};

// Connects phase-local secondary recording to the existing common Runnable
// worker owner without assigning queue submission or completion authority.
class SingleGpuPhaseCommandRecordingExecutor {
public:
  virtual ~SingleGpuPhaseCommandRecordingExecutor() = default;
  virtual void
  record(SingleGpuSecondaryCommandBatchScratch &batch) noexcept = 0;
};

// Provides one backend-exclusive staging pair reused by dependency-ordered
// post-attention quantized stages for a single live survivor cohort.
struct SingleGpuPostAttentionQuantizedBatchScratch {
  SingleGpuPostAttentionQuantizedBatchScratch(
      TensorHandle float32_input, TensorHandle selected_input,
      TensorHandle float32_output, TensorHandle selected_output);
  SingleGpuPostAttentionQuantizedBatchScratch(
      SingleGpuPostAttentionQuantizedBatchScratch &&) noexcept;
  SingleGpuPostAttentionQuantizedBatchScratch &
  operator=(SingleGpuPostAttentionQuantizedBatchScratch &&) noexcept;
  SingleGpuPostAttentionQuantizedBatchScratch(
      const SingleGpuPostAttentionQuantizedBatchScratch &) = delete;
  SingleGpuPostAttentionQuantizedBatchScratch &
  operator=(const SingleGpuPostAttentionQuantizedBatchScratch &) = delete;
  ~SingleGpuPostAttentionQuantizedBatchScratch();

  // The two views of each physical range differ only in descriptor dtype.
  TensorHandle input;
  TensorHandle selected_input;
  TensorHandle output;
  TensorHandle selected_output;
  std::size_t formed_batches = 0;
  std::size_t formed_logical_operations = 0;
  std::size_t maximum_attention_output_batch_rows = 0;

};

void validate_single_gpu_transformer_unit_capacity(
    const SingleGpuTransformerUnitGeometry &geometry,
    const SingleGpuTransformerUnitResources &resources,
    const SingleGpuTransformerUnitLimits &limits);

struct SingleGpuTransformerUnitCompletion {
  RequestId request;
  std::uint64_t transaction = 0;
  int layer = -1;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_begin = 0;
  std::uint64_t request_epoch = 0;
};

class SingleGpuTransformerUnitCompletionRoute {
public:
  virtual ~SingleGpuTransformerUnitCompletionRoute() = default;
  virtual void
  deliver(const SingleGpuTransformerUnitCompletion &completion) noexcept = 0;
};

// A family adapter uses this form when its semantic graph is not the original
// dense-Llama 13-stage sequence. Root roles are positional: an empty entry
// denotes an input produced by an earlier stage or by the attention bridge;
// a nonempty entry must be satisfied exactly once by the frozen root manifest.
struct SingleGpuTransformerSequenceStage {
  std::string semantic_role;
  PreparedSingleGpuTransformerGemm dispatch;
  VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
  std::uint64_t operation_offset = 0;
  std::vector<std::string> external_input_roles;
};

// Immutable validated sequence metadata; it owns no invocation buffers.
struct SingleGpuTransformerSequenceStructure;

struct SingleGpuTransformerUnitPreparation {
  SingleGpuTransformerUnitIdentity identity;
  SingleGpuTransformerUnitGeometry geometry;
  std::shared_ptr<VulkanRuntime> runtime;
  std::vector<PreparedVulkanTransfer> initial_h2d;
  SingleGpuRootManifestAuthority root_manifest;
  std::vector<SingleGpuRootRequirementAuthority> root_requirements;
  std::vector<SingleGpuResidentRootAuthority> resident_roots;
  PreparedSingleGpuTransformerGemm input_rmsnorm;
  PreparedSingleGpuTransformerGemm query_projection;
  PreparedSingleGpuTransformerGemm key_projection;
  PreparedSingleGpuTransformerGemm value_projection;
  PreparedSingleGpuTransformerGemm rope;
  std::vector<PreparedVulkanTransfer> attention_input_d2h;
  PreparedTransformerAttentionProvider attention_provider;
  // A valid view selects the precharged, parameterized causal prefill reader.
  // The layer unit owns its compiled command until the covering completion.
  TensorHandle compiled_prefill_parameters;
  std::shared_ptr<SingleGpuTransformerEvaluationCommandScratch>
      compiled_prefill_command;
  PreparedVulkanTransfer attention_output_h2d;
  PreparedSingleGpuTransformerGemm attention_output_projection;
  PreparedSingleGpuTransformerGemm first_residual;
  PreparedSingleGpuTransformerGemm post_attention_rmsnorm;
  PreparedSingleGpuTransformerGemm gate_projection;
  PreparedSingleGpuTransformerGemm up_projection;
  PreparedSingleGpuTransformerGemm silu_multiply;
  PreparedSingleGpuTransformerGemm down_projection;
  PreparedSingleGpuTransformerGemm final_residual;
  PreparedVulkanTransfer final_output_d2h;
  std::shared_ptr<SingleGpuTransformerUnitCompletionRoute> completion_route;
  std::uint64_t output_storage_generation = 0;
  std::string output_semantic_role;
  std::uint32_t output_representation_revision = 0;
  std::vector<SingleGpuTransformerSequenceStage> sequence;
  std::size_t pre_attention_stage_count = 0;
  std::shared_ptr<const SingleGpuTransformerSequenceStructure> sequence_structure;
};

SingleGpuTransformerUnitResources inspect_single_gpu_transformer_unit_resources(
    const SingleGpuTransformerUnitPreparation &preparation);

class PreparedSingleGpuTransformerUnit {
public:
  class Impl;
  PreparedSingleGpuTransformerUnit() noexcept;
  explicit PreparedSingleGpuTransformerUnit(std::unique_ptr<Impl>) noexcept;
  PreparedSingleGpuTransformerUnit(const PreparedSingleGpuTransformerUnit &) =
      delete;
  PreparedSingleGpuTransformerUnit &
  operator=(const PreparedSingleGpuTransformerUnit &) = delete;
  PreparedSingleGpuTransformerUnit(
      PreparedSingleGpuTransformerUnit &&) noexcept;
  PreparedSingleGpuTransformerUnit &
  operator=(PreparedSingleGpuTransformerUnit &&) noexcept;
  ~PreparedSingleGpuTransformerUnit();
  explicit operator bool() const noexcept;

  std::shared_ptr<const SingleGpuTransformerSequenceStructure>
  sequence_structure() const noexcept;

  // Takes the validated sequence, roots and transfer resources into a retained
  // program. The containing command owner must retire before this object.
  class RetainedCpuBridge {
  public:
    RetainedCpuBridge(RetainedCpuBridge &&) noexcept;
    RetainedCpuBridge &operator=(RetainedCpuBridge &&) = delete;
    RetainedCpuBridge(const RetainedCpuBridge &) = delete;
    RetainedCpuBridge &operator=(const RetainedCpuBridge &) = delete;
    ~RetainedCpuBridge();
    std::span<PreparedSingleGpuTransformerGemm> pre_attention_phase();
    std::span<PreparedSingleGpuTransformerGemm> post_attention_phase();
    std::vector<RetainedVulkanTransferProgram> inputs;
    std::vector<RetainedVulkanTransferProgram> outputs;
    PreparedTransformerAttentionProvider provider;

  private:
    friend class PreparedSingleGpuTransformerUnit;
    explicit RetainedCpuBridge(std::unique_ptr<Impl> unit) noexcept;
    std::unique_ptr<Impl> unit_;
  };
  RetainedCpuBridge release_retained_cpu_bridge();

private:
  SingleGpuResidentRootAuthority
  planned_output_root_for_evaluation() const noexcept;
  std::unique_ptr<Impl> impl_;
  friend PreparedSingleGpuTransformerUnit
  prepare_single_gpu_transformer_unit(SingleGpuTransformerUnitPreparation,
                                      const SingleGpuTransformerUnitLimits &);
  friend class SingleGpuTransformerUnitAuthority;
  friend class TransformerVulkanBackend;
};

PreparedSingleGpuTransformerUnit prepare_single_gpu_transformer_unit(
    SingleGpuTransformerUnitPreparation preparation,
    const SingleGpuTransformerUnitLimits &limits);

// Separates the post-attention batching boundaries used by the CPU-bridge
// diagnosis without exporting architecture policy into the provider owner.
enum class SingleGpuCpuAttentionComposition {
  Composed,
  Serialized,
  MemberBatched,
  QuantizedBatched
};

enum class SingleGpuCpuAttentionQuantizedSelection {
  All,
  ThirdOnly,
  ExcludeThird
};

struct SingleGpuTransformerUnitSnapshot {
  bool prepared = false;
  bool executing = false;
  bool attention_admitting = false;
  bool attention_pending = false;
  bool attention_waiting = false;
  bool attention_settled = false;
  bool gpu_composed_layer_pending = false;
  bool post_gpu_execution_authority_active = false;
  bool cancellation_requested = false;
  std::uint64_t completed = 0;
  std::uint64_t cancelled_before_execution = 0;
  std::uint64_t cancelled_at_attention_boundary = 0;
};

class SingleGpuTransformerUnitAuthority {
public:
  void prepare(PreparedSingleGpuTransformerUnit prepared) noexcept;
  // Submits an ordered sequence of already prepared resident layers under one
  // final fence. A nonzero cohort width groups layer-major authorities into
  // physical-M stages while each member keeps its own provider, root,
  // cancellation, and later in-order logical completion.
  // Optional ingress is moved into the existing command owner and encoded
  // before the first layer; no standalone submit or input fence is needed.
  static bool submit_prepared_evaluation(
      std::span<SingleGpuTransformerUnitAuthority *> authorities,
      const std::shared_ptr<SingleGpuTransformerEvaluationCommandScratch>
          &evaluation_command,
      bool observe_first_layer = true,
      bool compiled_attention_preformed = false,
      std::size_t cohort_width = 0,
      PreparedSingleGpuFloat32Dispatch ingress = {}) noexcept;
  // Forms each corresponding pre/post GEMM stage of one prepared physical
  // layer. The caller owns the packing bank until the covering GPU submission
  // settles; this function never publishes or retires logical members.
  static void form_prepared_physical_layer(
      std::span<SingleGpuTransformerUnitAuthority *> authorities,
      std::vector<PreparedSingleGpuTransformerGemm *> &dispatch_scratch,
      SingleGpuPostAttentionQuantizedBatchScratch &quantized_scratch) noexcept;
  // Wait for this submitted layer's GPU command and return only its command
  // generation. The semantic attention/result authority remains live and is
  // settled later in layer order against the covering queue completion.
  void recycle_prepared_evaluation_command() noexcept;
  static bool form_prepared_evaluation_attention(
      std::span<SingleGpuTransformerUnitAuthority *> authorities) noexcept;
  // Submits a layer-major request cohort as one evaluation-owned primary.
  // Every layer shares the same fixed request width; logical authorities and
  // completion publication remain request/layer local after the covering
  // fence completes.
  static bool submit_prepared_decode_cohort_evaluation(
      std::span<SingleGpuTransformerUnitAuthority *> authorities,
      std::size_t request_count,
      const SingleGpuPostAttentionQuantizedBatchScratch *post_attention_scratch,
      PreparedSingleGpuFloat32Dispatch *embedding,
      PreparedSingleGpuFloat32Dispatch *final_norm,
      PreparedSingleGpuTransformerGemm *final_projection,
      PreparedSingleGpuFloat32Dispatch *softcap,
      PreparedSingleGpuFloat32Dispatch *argmax,
      const std::shared_ptr<SingleGpuTransformerRetainedDecodeCommands>
          &retained_commands,
      const TensorHandle &decode_parameters,
      std::span<PreparedSingleGpuTransformerGemm> decode_prefix = {},
      const VulkanBufferSlice *compiled_root_packet = nullptr,
      std::span<const std::byte> compiled_root_addresses = {},
      std::span<const VulkanBufferSlice> attention_parameter_roots = {},
      std::span<PreparedSingleGpuFloat32Dispatch> sampling = {}) noexcept;
  // Retires one already-covered whole-token decode generation in one provider
  // transition. The caller supplies the immutable layer-major authority list;
  // no request/layer command, fence, or scratch owner is reconstructed here.
  static void settle_prepared_decode_cohort_evaluation(
      std::span<SingleGpuTransformerUnitAuthority *> authorities,
      std::span<const VulkanQueueCompletionAuthority> completions) noexcept;
  // Activates the CPU completion record for a later layer whose GPU commands
  // already belong to the evaluation-wide submission.
  void admit_prepared_evaluation_attention() noexcept;
  // Settles a later evaluation member without a second CPU Runnable after the
  // first member has established the shared covering completion.
  void settle_prepared_evaluation_attention_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  VulkanQueueCompletionAuthority gpu_composed_layer_completion() const noexcept;
  // Cancels and synchronously acknowledges a later evaluation layer that was
  // physically submitted but never reached its logical scheduler boundary.
  void cancel_and_drain_prepared_evaluation_attention() noexcept;
  void cancel_and_drain_prepared_evaluation_attention_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  void settle_attention() noexcept;
  void settle_attention(CpuCompletionRecord completion) noexcept;
  // Publish/cancel already-executed layer results after attention settlement.
  // This operation records and submits no GPU arithmetic or transfer commands.
  static void settle_prepared_evaluation_post(
      std::span<SingleGpuTransformerUnitAuthority *> authorities) noexcept;
  SingleGpuResidentRootAuthority take_output_resident_root(
      VulkanBufferSlice destination, std::uint64_t storage_generation,
      std::string semantic_role, std::uint32_t representation_revision);
  // Publish only at the current safe attention boundary; return false while
  // another phase executes. This intent never retires GPU readers.
  bool try_request_cancel_at_attention_boundary() noexcept;
  void request_cancel_at_attention_boundary() noexcept;
  void cancel_before_execution() noexcept;
  SingleGpuTransformerUnitSnapshot snapshot() const noexcept;

private:
  // Settles a previously queued complete layer after M17 has observed its
  // covering fence. Returns false when no GPU composition was submitted.
  bool settle_gpu_composed_layer() noexcept;
  // Freeze the settled member set before retained result retirement.
  static void claim_post_attention_batch(
      std::span<SingleGpuTransformerUnitAuthority *> authorities) noexcept;
  void settle_attention_impl(const CpuCompletionRecord *completion) noexcept;
  void settle_attention_covered_impl(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  void settle_attention_direct_impl() noexcept;
  mutable std::mutex mutex_;
  PreparedSingleGpuTransformerUnit prepared_;
  std::shared_ptr<std::atomic<bool>> attention_cancel_intent_;
  SingleGpuTransformerUnitSnapshot snapshot_;
  SingleGpuResidentRootAuthority completed_output_root_;
};

} // namespace vulformer

#endif
