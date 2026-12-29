#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/physical_operation/compiled_attention_parameter_layout.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/vulkan_provider/vulkan_kv_candidate_queue_predecessor.hpp"
#include "gemm_backend.hpp"
#include "vulkan_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vulformer {

// Startup-only opt-in checks remain active in Release builds. They validate
// granted invocation workspace, not unadmitted capacity waiting for a planner.
void set_attention_workspace_checks_enabled(bool enabled) noexcept;

// Noncompiled grouped decode publishes 67 complete pointers followed by
// visibility and score coefficients. Initialization owns the same ABI.
inline constexpr std::size_t kSingleGpuDecodeCohortArgumentBytes =
    (67 * 2 + 4) * sizeof(std::uint32_t);
inline constexpr std::size_t kSingleGpuSummaryArgumentBytes = 11 * sizeof(vk::DeviceAddress);

class SingleGpuRetainedCommandCache;
class SingleGpuAttentionRecording;
class VulkanKvRequestReservation;
class PreparedVulkanKvCandidateWrite;
struct VulkanBufferSlice;

// Owns one generation/layer's current parameter and split-workspace pins,
// plus a selected immutable recording. Backend-owned bounded lookup may share
// that recording across generations; each logical chunk still supplies its
// current grants/frame and retains the existing publication/completion owner.
class SingleGpuCompiledDecodeAttention {
public:
  // Canonical mapped-parameter ABI: headers precede layer-major records.
  // Optional per-query rotary ends follow this entire metadata prefix; they
  // never reuse an attention header/status word. Both capacity owners and the
  // compiled reader use these checked counts. Shader record ABI is unchanged.
  static constexpr std::size_t parameter_header_words =
      CompiledAttentionParameterLayout::parameter_header_words;
  static constexpr std::size_t parameter_layer_record_words =
      CompiledAttentionParameterLayout::parameter_layer_record_words;
  static constexpr checked::Result<std::size_t>
  parameter_row_words(std::size_t layers,
                      std::size_t rotary_words_per_row = 0) noexcept {
    return CompiledAttentionParameterLayout::parameter_row_words(
        layers, rotary_words_per_row);
  }
  static constexpr checked::Result<std::size_t>
  parameter_metadata_prefix_words(std::size_t rows,
                                  std::size_t layers) noexcept {
    return CompiledAttentionParameterLayout::parameter_metadata_prefix_words(
        rows, layers);
  }
  class Impl;
  using Cache = SingleGpuRetainedCommandCache;
  SingleGpuCompiledDecodeAttention() noexcept = default;
  explicit SingleGpuCompiledDecodeAttention(std::shared_ptr<Cache> cache) noexcept;
  // Backend-owned lookup survives graph replacement without retaining its
  // current parameter bank or split workspace. Bounds include all its banks.
  static constexpr std::size_t default_cache_entries = kVulkanRetainedCommandCacheDefaultEntries;
  static std::shared_ptr<Cache> create_recording_cache(
      std::string diagnostic_name = {}, std::size_t capacity = default_cache_entries);
  static void clear_recording_cache(const std::shared_ptr<Cache> &cache);
  // Observe lookup ownership separately from invocation-held recordings.
  static std::size_t
  test_only_recording_cache_size(const std::shared_ptr<Cache> &cache);
  const std::shared_ptr<Cache> &recording_cache() const noexcept { return cache_; }

  // Optional points in the executing primary's pool, never a cached body's.
  enum class DiagnosticPoint : std::uint32_t {
    InputBegin,
    InputVisible,
    CandidatePublished,
    AttentionBegin,
    AttentionEnd,
    OutputVisible,
    SplitPartialEnd,
    SplitReductionBegin,
    Count,
  };
  static constexpr std::uint32_t diagnostic_point_count =
      static_cast<std::uint32_t>(DiagnosticPoint::Count);
  using DiagnosticQueries = std::pair<vk::QueryPool, std::uint32_t>;
  bool has_split_reduction() const noexcept;
  // The recorded dispatch must cover the current logical candidate end,
  // independently of the physical KV allocation runway.
  bool covers_token_end(std::size_t token_end) const noexcept;
  // A primary embeds both a secondary call and its current root publication.
  // Either may change independently when lookup imports a shared recording.
  using PrimaryBinding = std::pair<std::uint64_t,
                                  std::array<vk::DeviceAddress, 2>>;
  PrimaryBinding primary_binding() const noexcept;
  // Drop an idle invocation with a split pin. An optional target restricts
  // retirement to one storage generation. The shared recording stays cached.
  bool retire_workspace_if_idle(const TensorStorage *storage = nullptr) noexcept;

private:
  // Serialize immutable attention identity for the shared recording owner.
  // Current parameter/workspace pins never enter this diagnostic or lookup.

  friend class SingleGpuRetainedCommandCache;
  std::shared_ptr<Impl> impl_;
  std::shared_ptr<Cache> cache_;
  friend class PreparedSingleGpuPagedAttention;
  friend class SingleGpuPagedAttentionAuthority;
};

enum class SingleGpuPagedAttentionDeviceMemory {
  HostVisible,
  DeviceLocal,
};

struct SingleGpuPagedAttentionLimits {
  std::size_t in_flight_operations = 0;
  std::size_t query_rows = 0;
  std::size_t query_heads = 0;
  std::size_t kv_heads = 0;
  std::size_t visible_pages = 0;
  std::size_t tiles = 0;
  std::size_t summaries = 0;
  std::size_t reductions = 0;
  std::size_t descriptor_sets = 0;
  std::size_t descriptors = 0;
  std::size_t prepared_transfers = 0;
  std::size_t transfer_completions = 0;
  std::size_t command_buffers = 0;
  std::size_t fences = 0;
  std::size_t timestamp_query_pairs = 0;
  std::size_t retained_host_bytes = 0;
  std::size_t retained_device_bytes = 0;
  std::size_t clipped_page_bytes = 0;
  std::size_t staging_bytes = 0;
  std::size_t workspace_bytes = 0;
  SingleGpuPagedAttentionDeviceMemory device_memory =
      SingleGpuPagedAttentionDeviceMemory::HostVisible;
};

struct SingleGpuPagedAttentionIdentity {
  std::uint64_t operation = 0;
  // The service epoch and KV step transaction are distinct authorities: a
  // request may publish many candidate steps within one service epoch.
  std::uint64_t request_epoch = 0;
  std::uint64_t transaction = 0;
};

struct SingleGpuPagedAttentionCompletion {
  RequestId request;
  std::uint64_t request_epoch = 0;
  std::uint64_t transaction = 0;
  int layer = -1;
  std::uint64_t operation = 0;
};

class SingleGpuPagedAttentionCompletionRoute {
public:
  virtual ~SingleGpuPagedAttentionCompletionRoute() = default;
  virtual void
  deliver(const SingleGpuPagedAttentionCompletion &completion) noexcept = 0;
};

class PreparedSingleGpuPagedAttention {
public:
  class Impl;
  PreparedSingleGpuPagedAttention() noexcept;
  explicit PreparedSingleGpuPagedAttention(std::unique_ptr<Impl>) noexcept;
  PreparedSingleGpuPagedAttention(const PreparedSingleGpuPagedAttention &) =
      delete;
  PreparedSingleGpuPagedAttention &
  operator=(const PreparedSingleGpuPagedAttention &) = delete;
  PreparedSingleGpuPagedAttention(PreparedSingleGpuPagedAttention &&) noexcept;
  PreparedSingleGpuPagedAttention &
  operator=(PreparedSingleGpuPagedAttention &&) noexcept;
  ~PreparedSingleGpuPagedAttention();
  explicit operator bool() const noexcept;
  // Replaces compatible resident chunk commands with one physical
  // request-cohort dispatch. Logical providers and KV authorizations remain
  // request-local and are later bound to the same covering submission.
  static bool try_form_decode_cohort(
      std::span<PreparedSingleGpuPagedAttention *> members,
      std::span<PreparedVulkanKvCandidateWrite *> candidates,
      SingleGpuCompiledDecodeAttention *compiled = nullptr,
      const TensorHandle *parameters = nullptr, bool *compiled_built = nullptr,
      bool *compiled_reused = nullptr, bool *compiled_candidate_write = nullptr,
      std::size_t parameter_row = 0,
      const VulkanBufferSlice *fallback_arguments = nullptr,
      const VulkanBufferSlice *parameter_root = nullptr) noexcept;

private:
  // Resolve location changes through the original resident preparation before
  // submission or handoff to an enclosing physical composition.
  void refresh_unsubmitted_resident_preparation();
  std::shared_ptr<TensorStorage> resident_workspace() const noexcept;
  std::unique_ptr<Impl> impl_;
  friend class SingleGpuPagedAttentionAuthority;
  friend class PreparedTransformerAttentionProvider;
  friend PreparedSingleGpuPagedAttention prepare_single_gpu_paged_attention(
      PreparedCpuFloat32PagedCachedAttention,
      const std::shared_ptr<VulkanRuntime> &,
      const SingleGpuPagedAttentionLimits &, SingleGpuPagedAttentionIdentity,
      std::shared_ptr<SingleGpuPagedAttentionCompletionRoute>);
  friend PreparedSingleGpuPagedAttention prepare_gpu_resident_paged_attention(
      struct SingleGpuResidentPagedAttentionSpec,
      const std::shared_ptr<VulkanRuntime> &,
      const SingleGpuPagedAttentionLimits &, SingleGpuPagedAttentionIdentity,
      std::shared_ptr<SingleGpuPagedAttentionCompletionRoute>);
  friend PreparedSingleGpuPagedAttention
  prepare_gpu_resident_compact_mla_attention(
      struct SingleGpuResidentCompactMlaAttentionSpec,
      const std::shared_ptr<VulkanRuntime> &,
      const SingleGpuPagedAttentionLimits &, SingleGpuPagedAttentionIdentity,
      std::shared_ptr<SingleGpuPagedAttentionCompletionRoute>);
};

PreparedSingleGpuPagedAttention prepare_single_gpu_paged_attention(
    PreparedCpuFloat32PagedCachedAttention prepared,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuPagedAttentionLimits &limits,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> completion_route);

// Binds one canonical request transaction to already resident F32 GPU pages.
// Candidate K/V must have been copied and published by the GPU writer before
// submit; output remains device-local and no full-history mirror is created.
// Compact attention consumes an already absorbed nonrotary query, and returns
// its weighted latent context. The physical value pages contain shared rotary
// keys; the later value projection belongs to the ordinary matrix provider.
struct SingleGpuResidentLatentAttentionLayout {
  TensorHandle rotary_queries;
  int rotary_width = 0;
};

struct VulkanQwen4SparseKvView;
class PreparedSingleGpuFloat32Dispatch;

// The architecture owns the immutable index stages. The paged reader takes
// their current page table from its own authorization, alongside the writer
// for that same transaction.
struct SingleGpuResidentSelectedAttention {
  VulkanBufferSlice page_table;
  std::size_t workspace_bytes = 0;
  std::function<std::vector<PreparedSingleGpuFloat32Dispatch>(
      const VulkanQwen4SparseKvView &)> prepare;
};

struct SingleGpuResidentPagedAttentionSpec {
  RequestPagedKvLayerAuthorization authorization;
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  CpuFloat32PagedCachedAttentionConfig config;
  std::vector<int> cache_positions;
  TensorHandle queries;
  TensorHandle output;
  std::optional<TensorHandle> attention_sinks;
  // Dependency-ordered evaluation layers may share one admitted summary
  // allocation. Each command retains this storage through final completion.
  std::shared_ptr<TensorStorage> shared_summary_storage;
  // Correctness retains stable scalar QK order. Performance may select the
  // subgroup-parallel fused page summary when the exact device supports it.
  ComputationMode computation_mode = ComputationMode::Correctness;
  bool evaluation_owned_fence = false;
  // A retained multi-request program may defer the otherwise
  // throwaway request-local dispatch until this owner forms its one physical
  // descriptor-indexed cohort. Request-local KV and completion authority are
  // still prepared normally. Multiple rows require the retained cohort;
  // only ordinary single-row work can use the individual decode fallback.
  bool defer_decode_cohort_dispatch = false;
  // This compact layout requires deferred, evaluation-owned
  // execution. It cannot enter the standalone GQA summary fallback.
  std::optional<SingleGpuResidentLatentAttentionLayout> latent_layout;
  // Enable ordinary page-reader batching for small causal prefills as well.
  // Wide fixed-buffer prefills already group compatible rows in this reader.
  bool batch_prefill_rows = false;
  // Borrow the slot's coherent attention frame through ordinary completion.
  // Summary/reduce and formed-cohort execution are mutually exclusive users.
  std::optional<VulkanBufferSlice> invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;
  std::shared_ptr<const ResidentPagedAttentionTaskPlan> task_plan;
  // Exclusive image interval ends for these query rows. This shape uses
  // materialized per-row tiles. Each slice reads the complete layer candidate
  // via existing publication or an exact queued candidate-write dependency.
  std::vector<int> image_block_ends;
  // With a read-only encoder-prefix grant, attend to these current rows
  // directly in device scratch. Neither plane owns persistent KV pages.
  std::optional<TensorHandle> canvas_keys;
  std::optional<TensorHandle> canvas_values;
  std::optional<SingleGpuResidentSelectedAttention> selected_attention;
};

// Classifies only device/page facts needed by the fused ordinary summary.
// Public admission and direct preparation share this owner so an experiment
// cannot publish on a device that the kernel will later reject.
bool supports_fused_gpu_resident_attention(
    const VulkanComputeCapabilitySnapshot &capability,
    std::size_t tokens_per_page) noexcept;

// Wide prefill shares K/V among a tile of queries. The owning retained
// evaluation verifies the backing/activation representation separately.
bool supports_tiled_prefill_attention(
    const VulkanComputeCapabilitySnapshot &capability,
    std::size_t rows, std::size_t heads, std::size_t key_dimension,
    std::size_t value_dimension) noexcept;

bool supports_matrix_prefill_attention(
    const VulkanComputeCapabilitySnapshot &capability,
    std::size_t rows) noexcept;

// A multi-row compiled reader binds one zero-origin K/V descriptor interval.
// Check the reservation's physical extent and the device descriptor limits
// before selecting that reader; an ineligible interval keeps the page reader.
// Returns the actual bindable token bound, clipped to this origin's backing,
// or zero when the current prefix cannot use the compiled reader. Shared by
// admission and retained replay; a fixed horizon alone can span other buffers.
std::size_t compiled_causal_attention_interval_capacity(
    const VulkanKvRequestReservation &reservation, int semantic_layer,
    int required_token_end, const VulkanRuntime &runtime);
bool can_bind_compiled_causal_attention_interval(
    const VulkanKvRequestReservation &reservation, int semantic_layer,
    int required_token_end, const VulkanRuntime &runtime);

// Timing counts dispatches, not the per-head cells written by a batched
// dispatch. Compact MLA keeps its separate, unbatched head geometry.
std::size_t gpu_resident_paged_attention_dispatch_count(
    std::size_t summary_slots, std::size_t query_rows,
    std::size_t query_heads, bool batch_heads);

// Derives one resident operation's exact resource envelope from its canonical
// page-aware task plan. Callers may reserve a larger envelope for future
// chunks, but must not infer descriptor or workspace counts independently.
SingleGpuPagedAttentionLimits plan_gpu_resident_paged_attention_limits(
    const SingleGpuResidentPagedAttentionSpec &spec,
    const std::shared_ptr<VulkanRuntime> &runtime);

PreparedSingleGpuPagedAttention prepare_gpu_resident_paged_attention(
    SingleGpuResidentPagedAttentionSpec spec,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuPagedAttentionLimits &limits,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> completion_route);

// Cross-attention with one already-rotated query row and a committed KV
// interval. The caller retains the request's planning or physical lease.
struct SingleGpuCommittedPagedAttentionSpec {
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  int layer;
  int committed_tokens;
  CpuFloat32PagedCachedAttentionConfig config;
  TensorHandle queries;
  TensorHandle output;
  ComputationMode computation_mode;
  std::shared_ptr<TensorStorage> summary_workspace;
};

SingleGpuPagedAttentionLimits plan_gpu_committed_paged_attention_limits(
    const SingleGpuCommittedPagedAttentionSpec &spec);

PreparedSingleGpuPagedAttention prepare_gpu_committed_paged_attention(
    SingleGpuCommittedPagedAttentionSpec spec,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> completion_route);

// Uses the same request page transaction and stable reduction as ordinary
// resident attention, but interprets physical K/V pages as compact latent and
// shared rotary rows. Immutable KV-B is read during summary computation; no
// expanded committed K/V pages or host history are constructed.
struct SingleGpuResidentCompactMlaAttentionSpec {
  RequestPagedKvLayerAuthorization authorization;
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  // Task geometry supplies causal visibility, tile size, score scale, and
  // context width. Its key width is the latent width; physical value pages
  // instead contain one rotary vector per token.
  CpuFloat32PagedCachedAttentionConfig task_config;
  int nonrotary_query_width = 0;
  int rotary_width = 0;
  std::vector<int> cache_positions;
  TensorHandle queries;
  TensorHandle rotary_queries;
  TensorHandle kv_b_weight;
  TensorHandle output;
  std::shared_ptr<TensorStorage> shared_summary_storage;
  // Borrow the slot's coherent attention frame through ordinary completion.
  // Summary/reduce and formed-cohort execution are mutually exclusive users.
  std::optional<VulkanBufferSlice> invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;
};

SingleGpuPagedAttentionLimits plan_gpu_resident_compact_mla_attention_limits(
    const SingleGpuResidentCompactMlaAttentionSpec &spec,
    const std::shared_ptr<VulkanRuntime> &runtime);

PreparedSingleGpuPagedAttention prepare_gpu_resident_compact_mla_attention(
    SingleGpuResidentCompactMlaAttentionSpec spec,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuPagedAttentionLimits &limits,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> completion_route);

struct SingleGpuPagedAttentionSnapshot {
  bool prepared = false;
  bool submitted = false;
  std::uint64_t completed = 0;
  std::uint64_t cancelled_before_submission = 0;
};

class SingleGpuPagedAttentionAuthority {
public:
  void prepare(PreparedSingleGpuPagedAttention prepared) noexcept;
  static bool try_form_decode_cohort(
      std::span<SingleGpuPagedAttentionAuthority *> members,
      std::span<PreparedVulkanKvCandidateWrite *> candidates,
      SingleGpuCompiledDecodeAttention *compiled = nullptr,
      const TensorHandle *parameters = nullptr, bool *compiled_built = nullptr,
      bool *compiled_reused = nullptr, bool *compiled_candidate_write = nullptr,
      std::size_t parameter_row = 0,
      const VulkanBufferSlice *fallback_arguments = nullptr,
      const VulkanBufferSlice *parameter_root = nullptr) noexcept;
  // Records the already formed cohort attention once after every member's
  // candidate copy has been recorded into the same external command.
  static void
  replay_decode_cohort(std::span<SingleGpuPagedAttentionAuthority *> members,
                       vk::CommandBuffer command,
                       std::optional<SingleGpuCompiledDecodeAttention::DiagnosticQueries>
                           phase_queries = {}) noexcept;
  // A retained primary may execute the generation's already recorded
  // compiled secondary again. Fresh logical cohort authorities still adopt
  // submission state for the current token.
  static bool compiled_decode_cohort_matches(
      std::span<SingleGpuPagedAttentionAuthority *> members,
      const SingleGpuCompiledDecodeAttention &compiled) noexcept;
  static void adopt_retained_decode_cohort(
      std::span<SingleGpuPagedAttentionAuthority *> members) noexcept;
  static vk::CommandBuffer prepare_decode_cohort_command(
      std::span<SingleGpuPagedAttentionAuthority *> members) noexcept;
  void submit() noexcept;
  // Queues resident attention after the exact already-submitted candidate
  // copy on the same ordered Vulkan queue. Logical candidate publication is
  // still performed only after the copy fence settles.
  void
  submit_after(const VulkanKvCandidateQueuePredecessor &predecessor) noexcept;
  // Submits a candidate page copy and dependent resident attention under one
  // fence. Logical candidate publication remains completion-gated.
  void
  submit_with_candidate(PreparedVulkanKvCandidateWrite &candidate) noexcept;
  // The Transformer phase owner may place this already-recorded resident
  // command behind its Q/K/V work and ahead of its post-attention work.  The
  // supplied final submission identity then remains the sole fence authority
  // for attention settlement; logical KV publication is still owned by the
  // attention provider after that covering completion.
  bool ready_for_transformer_composition(
      const std::shared_ptr<VulkanRuntime> &runtime) const noexcept;
  std::shared_ptr<TensorStorage>
  shared_resident_workspace_for_composition() const noexcept;
  vk::CommandBuffer prepare_command_for_transformer_composition() noexcept;
  // Replays the already-bound attention body into an evaluation-owned
  // primary command while this authority retains descriptors and dispatches.
  // Before primary recording, move noncompiled compute into leases held by
  // the covering command owner. Grouped members share one physical body.
  void prepare_retained_compute(
      std::vector<VulkanRetainedComputeCommand> &commands,
      const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache> &cache = {});
  void replay_into_transformer_composition(vk::CommandBuffer command) noexcept;
  void mark_transformer_composition_pending() noexcept;
  void mark_transformer_composition_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void complete() noexcept;
  // The split form lets a coupled candidate writer settle from this exact
  // later queue completion before attention publishes its M17 route.
  VulkanQueueCompletionAuthority wait_for_completion() noexcept;
  // Consumes a typed later-queue proof without issuing another host wait.
  // Evaluation composition uses this only after the first layer has observed
  // the shared final fence; route delivery and candidate publication remain
  // owned by the individual logical layer.
  void complete_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  void complete_after_wait() noexcept;
  void cancel_before_submission() noexcept;
  SingleGpuPagedAttentionSnapshot snapshot() const noexcept;

private:
  // Caller holds mutex_ once this authority owns the prepared value.
  void refresh_unsubmitted_resident_preparation() noexcept;
  mutable std::mutex mutex_;
  PreparedSingleGpuPagedAttention prepared_;
  // The submitted operation is temporarily owned by complete() while its
  // fence waits outside this mutex; no second operation may reuse the slot.
  bool completion_in_progress_ = false;
  bool completion_waited_ = false;
  SingleGpuPagedAttentionSnapshot snapshot_;
};

} // namespace vulformer

#endif
