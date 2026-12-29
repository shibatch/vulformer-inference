#pragma once

#include "attention/attention_score_transform.hpp"
#include "attention/causal_group_selection.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "kv/request_paged_kv_state.hpp"
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace vulformer {

class CpuFloat32GptOssSlidingAttentionExecutor;
class CpuPagedCachedAttentionRunnableSubmission;
class CpuPagedCachedAttentionPublication;
class PagedCachedAttentionAuthorityAccess;

enum class PagedCachedAttentionVisibility { FullCausal, SlidingCausal };

inline constexpr int kCpuPagedCachedAttentionTileTokens = 32;

struct CpuFloat32PagedCachedAttentionConfig {
  int query_rows = 0;
  int query_head_count = 0;
  int kv_head_count = 0;
  int key_head_dim = 0;
  int value_head_dim = 0;
  PagedCachedAttentionVisibility visibility =
      PagedCachedAttentionVisibility::FullCausal;
  int sliding_window = 0;
  float score_scale = 1.0f;
  AttentionScoreTransform score_transform = AttentionScoreTransform::None;
  float score_transform_param = 0.0f;
  int tile_tokens = kCpuPagedCachedAttentionTileTokens;
  // Compact MLA stores latent K and rotary K in the physical K/V banks.
  // Queries concatenate absorbed latent and rotary coordinates; output is
  // weighted latent context (key_head_dim == value_head_dim).
  std::optional<int> compact_rotary_head_dim;
  // Direct numerical callers retain the strict query path unless the serving
  // owner explicitly supplies Performance. KV storage is a separate axis.
  ComputationMode computation_mode = ComputationMode::Correctness;
  // Every query sees the complete candidate canvas and the same saved
  // prefix. Sliding layers keep the encoder's last window-minus-one rows.
  bool bidirectional_canvas = false;
  bool full_attention_image_blocks = false;
  std::optional<CausalGroupSelection> selected_groups;
  int query_head_dimension() const;
  int stored_value_head_dimension() const noexcept {
    return compact_rotary_head_dim.value_or(value_head_dim);
  }
  friend bool
  operator==(const CpuFloat32PagedCachedAttentionConfig &,
             const CpuFloat32PagedCachedAttentionConfig &) = default;
};

struct CpuFloat32PagedCachedAttentionWorkspace {
  ModelExecutionTensorBinding weighted_values;
  ModelExecutionTensorBinding maxima;
  ModelExecutionTensorBinding denominators;
  std::optional<ModelExecutionTensorBinding> reduced_maxima;
  std::optional<ModelExecutionTensorBinding> reduced_denominators;
  std::optional<ModelExecutionTensorBinding> candidate_keys_float32;
  std::optional<ModelExecutionTensorBinding> candidate_values_float32;
};

struct PagedCachedAttentionTask {
  int query_row = 0;
  int query_head = 0;
  int logical_begin = 0;
  int logical_end = 0;
  // With grouped selection these are ranks within the row's selection, which
  // maps to ordinary logical cache indices before reading the candidate/KV.
};

// Buffer-free logical work, usable before a future request transaction exists.
// Physical pages, tensor ranges and one-shot grants are checked at consumption.
class ResidentPagedAttentionTaskPlan final {
public:
  ResidentPagedAttentionTaskPlan(
      const CpuFloat32PagedCachedAttentionConfig &config,
      std::span<const int> positions, int tokens_per_page,
      bool deferred_dispatch, std::span<const int> image_block_ends = {});
  bool matches(const CpuFloat32PagedCachedAttentionConfig &config,
               std::span<const int> positions, int tokens_per_page,
               bool deferred_dispatch,
               std::span<const int> image_block_ends = {}) const noexcept;
  std::size_t canonical_task_count() const noexcept { return canonical_count_; }
  std::span<const PagedCachedAttentionTask> tasks() const noexcept {
    return tasks_;
  }

private:
  CpuFloat32PagedCachedAttentionConfig config_;
  std::vector<int> positions_, image_block_ends_;
  int page_tokens_ = 0;
  bool deferred_ = false;
  std::size_t canonical_count_ = 0;
  std::vector<PagedCachedAttentionTask> tasks_;
};

// Image block ends are exclusive. A zero entry is an ordinary causal row.
// Local sliding attention can see the rest of its current image block while
// retaining the causal window's lower bound. Global attention stays causal.
std::size_t paged_cached_attention_task_count(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> cache_positions, int tokens_per_page = 0,
    std::span<const int> image_block_ends = {});

// Returns the exact peak for reachable contiguous-row steps. The first and
// last values are first-row positions; each later step advances by stride.
// Sliding windows may need more page-split tiles between the endpoints.
std::size_t paged_cached_attention_peak_task_count(
    const CpuFloat32PagedCachedAttentionConfig &config,
    int first_position, int last_position, int position_stride,
    int tokens_per_page);

// Resident GPU summaries reuse their workspace after each query block. The
// logical tile inventory still covers the complete operation.
struct ResidentAttentionSummaryLayout {
  static constexpr std::size_t query_block_rows = 64;
  static constexpr std::size_t block_begin(std::size_t row) noexcept {
    return row / query_block_rows * query_block_rows;
  }
  static std::size_t workspace_for_tasks(
      std::span<const PagedCachedAttentionTask> tasks, std::size_t value_dim);

  std::size_t tasks;
  std::size_t workspace_bytes;
};

ResidentAttentionSummaryLayout resident_attention_summary_layout(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::size_t tiles_per_head);

// A recorded page grid includes empty causal tiles. Its capacity does not
// reserve physical KV.
ResidentAttentionSummaryLayout paged_cached_attention_summary_grid(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::size_t capacity_pages, int tokens_per_page);

// Bounds all contiguous-row steps ending at or before token_end, including
// sliding-window page alignment. Rounding is clipped to the model page limit.
ResidentAttentionSummaryLayout paged_cached_attention_summary_grid_envelope(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::size_t token_end, std::size_t maximum_tokens, int tokens_per_page,
    std::size_t granularity_pages);

// Produces stable logical tile order. A positive page boundary keeps every
// tile within one resident physical page without changing summary algebra.
std::vector<PagedCachedAttentionTask> plan_paged_cached_attention_tasks(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> cache_positions, int tokens_per_page = 0,
    std::span<const int> image_block_ends = {});

// The Vulkan selector publishes its indices to a host view after preparation.
using CpuPagedCachedAttentionSelection =
    std::variant<std::monostate, std::vector<std::size_t>, TensorHandle>;

class PreparedCpuFloat32PagedCachedAttention {
public:
  PreparedCpuFloat32PagedCachedAttention(
      RequestPagedKvLayerAuthorization authorization,
      CpuFloat32PagedCachedAttentionConfig config,
      std::span<const int> cache_positions, ModelExecutionTensorBinding queries,
      ModelExecutionTensorBinding new_keys,
      ModelExecutionTensorBinding new_values,
      CpuFloat32PagedCachedAttentionWorkspace workspace,
      ModelExecutionTensorBinding output,
      std::optional<ModelExecutionTensorBinding> attention_sinks =
          std::nullopt,
      std::span<const int> image_block_ends = {},
      CpuPagedCachedAttentionSelection selected_tokens = {});
  ~PreparedCpuFloat32PagedCachedAttention();
  PreparedCpuFloat32PagedCachedAttention(
      const PreparedCpuFloat32PagedCachedAttention &) = delete;
  PreparedCpuFloat32PagedCachedAttention &
  operator=(const PreparedCpuFloat32PagedCachedAttention &) = delete;
  PreparedCpuFloat32PagedCachedAttention(
      PreparedCpuFloat32PagedCachedAttention &&) noexcept;
  PreparedCpuFloat32PagedCachedAttention &
  operator=(PreparedCpuFloat32PagedCachedAttention &&) noexcept;

  const ModelExecutionTensorBinding &output() const noexcept;
  const TensorHandle *transferred_selection() const noexcept;
  void verify_transferred_selection() const noexcept;
  std::span<const PagedCachedAttentionTask> tasks() const noexcept;
  RequestId request() const noexcept;
  std::uint64_t transaction() const noexcept;
  int layer() const noexcept;

private:
  class Impl;
  friend class CpuFloat32PagedCachedAttentionExecutor;
  friend class CpuPagedCachedAttentionRunnableSubmission;
  friend class CpuPagedCachedAttentionPublication;
  friend class PagedCachedAttentionAuthorityAccess;
  friend class CpuPagedCachedAttentionProgram;
  RequestPagedKvLayerAuthorization borrow_authorization() const;
  std::unique_ptr<Impl> impl_;
};

// The fixed attention geometry and admitted position horizon determine the
// retained summary/task inventory. Allocation consumes these same descriptors.
class CpuPagedCachedAttentionProgramPlan {
public:
  CpuPagedCachedAttentionProgramPlan(
      CpuFloat32PagedCachedAttentionConfig config, int maximum_first_position,
      TensorDType activation_dtype);
  const CpuFloat32PagedCachedAttentionConfig &config() const noexcept {
    return config_;
  }
  int maximum_first_position() const noexcept {
    return maximum_first_position_;
  }
  std::size_t task_capacity() const noexcept { return task_capacity_; }
  std::size_t workspace_bytes() const noexcept { return workspace_bytes_; }
  CpuFloat32PagedCachedAttentionWorkspace allocate_workspace() const;

private:
  friend class CpuPagedCachedAttentionWorkspaceBankPlan;
  friend class CpuPagedCachedAttentionWorkspaceBank;
  std::array<std::optional<TensorDesc>, 5> workspace_descriptors() const;
  CpuFloat32PagedCachedAttentionWorkspace bind_workspace(
      const std::array<std::shared_ptr<TensorStorage>, 5> &storage) const;
  CpuFloat32PagedCachedAttentionConfig config_;
  int maximum_first_position_;
  std::size_t task_capacity_, workspace_bytes_ = 0;
  TensorDesc weighted_values_, maxima_, denominators_;
  std::optional<TensorDesc> candidate_keys_, candidate_values_;
};

class CpuPagedCachedAttentionWorkspaceBank;

// Serialized layers share peak bytes per semantic role. Concurrent requests
// allocate distinct banks; this resource owner does not schedule their use.
class CpuPagedCachedAttentionWorkspaceBankPlan {
public:
  explicit CpuPagedCachedAttentionWorkspaceBankPlan(
      std::span<const CpuPagedCachedAttentionProgramPlan> layers);
  std::size_t bytes() const noexcept { return total_bytes_; }
  CpuPagedCachedAttentionWorkspaceBank allocate() const;

private:
  std::array<std::size_t, 5> bytes_{};
  std::size_t total_bytes_ = 0;
};

class CpuPagedCachedAttentionWorkspaceBank {
public:
  CpuPagedCachedAttentionWorkspaceBank(
      CpuPagedCachedAttentionWorkspaceBank &&other) noexcept
      : storage_(std::move(other.storage_)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  CpuPagedCachedAttentionWorkspaceBank &
  operator=(CpuPagedCachedAttentionWorkspaceBank &&other) noexcept {
    if (this != &other) {
      storage_ = std::move(other.storage_);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }
  CpuPagedCachedAttentionWorkspaceBank(
      const CpuPagedCachedAttentionWorkspaceBank &) = delete;
  CpuPagedCachedAttentionWorkspaceBank &
  operator=(const CpuPagedCachedAttentionWorkspaceBank &) = delete;
  std::size_t bytes() const noexcept { return bytes_; }
  CpuFloat32PagedCachedAttentionWorkspace
  workspace(const CpuPagedCachedAttentionProgramPlan &layer) const;

private:
  friend class CpuPagedCachedAttentionWorkspaceBankPlan;
  explicit CpuPagedCachedAttentionWorkspaceBank(
      const std::array<std::size_t, 5> &bytes, std::size_t total_bytes);
  std::array<std::shared_ptr<TensorStorage>, 5> storage_;
  std::size_t bytes_;
};

// Retains the canonical operation's bindings and summaries. Every invocation
// still uses the established CPU Runnable/publication owner.
// The physical owner serializes prepare/rebind calls; immutable views may be
// consumed by its existing CPU workers. Rebinding requires
// all previous borrowers to have released their views and the old transaction
// to have committed or been abandoned; it adds no wait or completion owner.
// The selected physical owner supplies planned summary storage and serializes
// any layer programs borrowing the same bank. No per-layer bank is implicit.
class CpuPagedCachedAttentionProgram {
public:
  CpuPagedCachedAttentionProgram(
      CpuPagedCachedAttentionProgramPlan plan,
      RequestPagedKvLayerAuthorization authorization,
      std::span<const int> positions, ModelExecutionTensorBinding queries,
      ModelExecutionTensorBinding new_keys,
      ModelExecutionTensorBinding new_values,
      CpuFloat32PagedCachedAttentionWorkspace workspace,
      ModelExecutionTensorBinding output,
      std::optional<ModelExecutionTensorBinding> attention_sinks =
          std::nullopt);
  // Cold physical compilation changes only tensor bindings. It keeps the
  // canonical semantic policy and borrows the source's exact transaction grant;
  // the source itself is immutable and must not also be executed.
  static CpuPagedCachedAttentionProgram
  from_prepared(const PreparedCpuFloat32PagedCachedAttention &source,
                CpuPagedCachedAttentionProgramPlan plan,
                ModelExecutionTensorBinding queries,
                ModelExecutionTensorBinding new_keys,
                ModelExecutionTensorBinding new_values,
                CpuFloat32PagedCachedAttentionWorkspace workspace,
                ModelExecutionTensorBinding output);
  CpuPagedCachedAttentionProgram(const CpuPagedCachedAttentionProgram &) =
      delete;
  CpuPagedCachedAttentionProgram &
  operator=(const CpuPagedCachedAttentionProgram &) = delete;
  CpuPagedCachedAttentionProgram(CpuPagedCachedAttentionProgram &&) noexcept =
      default;
  CpuPagedCachedAttentionProgram &
  operator=(CpuPagedCachedAttentionProgram &&) noexcept = default;
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
  prepared() const;
  std::size_t maximum_token_end() const noexcept {
    return static_cast<std::size_t>(plan_.maximum_first_position()) +
           static_cast<std::size_t>(plan_.config().query_rows);
  }
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
  rebind(RequestPagedKvLayerAuthorization authorization,
         std::span<const int> positions);
  // Release only the consumed invocation grant after CPU publication and
  // borrower drain. Stable bindings and exact request/layer identity remain;
  // request-owned page-view storage can then be reused for the next step.
  void retire_invocation();
  // A later cold generation supplies another canonical preparation; its
  // physical tensors remain unused while the retained bindings stay stable.
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
  rebind(const PreparedCpuFloat32PagedCachedAttention &source);

private:
  CpuPagedCachedAttentionProgramPlan plan_;
  std::shared_ptr<PreparedCpuFloat32PagedCachedAttention> prepared_;
  const RequestPagedKvConfig *request_config_ = nullptr;
  int layer_ = -1;
};

struct PagedCachedAttentionAuthorityView {
  RequestId request;
  std::uint64_t transaction = 0;
  int layer = -1;
  int candidate_begin = 0;
  int candidate_end = 0;
  bool candidate_is_page_resident = false;
  const CpuFloat32PagedCachedAttentionConfig *config = nullptr;
  std::span<const int> positions;
  const ModelExecutionTensorBinding *queries = nullptr;
  const ModelExecutionTensorBinding *new_keys = nullptr;
  const ModelExecutionTensorBinding *new_values = nullptr;
  const CpuFloat32PagedCachedAttentionWorkspace *workspace = nullptr;
  const ModelExecutionTensorBinding *output = nullptr;
  const std::optional<ModelExecutionTensorBinding> *attention_sinks = nullptr;
  std::span<const PagedCachedAttentionTask> tasks;
  std::span<const HostKvTokenRangeView> host_ranges;
  std::shared_ptr<void> host_range_owner;
  KvPageResidencyTier residency = KvPageResidencyTier::Cpu;
  KvPageBackingKind backing = KvPageBackingKind::CpuRam;
  std::shared_ptr<const RequestPagedKvReservationAuthority> reservation;
  RequestId execution_request;
};

class PagedCachedAttentionAuthorityAccess {
public:
  static PagedCachedAttentionAuthorityView
  view(const PreparedCpuFloat32PagedCachedAttention &prepared);
  static void publish_candidate(
      const PreparedCpuFloat32PagedCachedAttention &prepared) noexcept;
};

class CpuFloat32PagedCachedAttentionExecutor {
public:
  void execute(const PreparedCpuFloat32PagedCachedAttention &) const noexcept;

private:
  friend class PagedCachedAttentionAuthorityAccess;
  friend class CpuFloat32GptOssSlidingAttentionExecutor;
  friend class CpuPagedCachedAttentionRunnableSubmission;
  friend class CpuPagedCachedAttentionPublication;
  void compute_tile(const PreparedCpuFloat32PagedCachedAttention &,
                    std::size_t task_index) const noexcept;
  // Executes the consecutive tiles owned by one query head.
  void compute_task_range(const PreparedCpuFloat32PagedCachedAttention &,
                          std::size_t begin, std::size_t end) const noexcept;
  void reduce(const PreparedCpuFloat32PagedCachedAttention &) const noexcept;
  void compute(const PreparedCpuFloat32PagedCachedAttention &) const noexcept;
  void publish(const PreparedCpuFloat32PagedCachedAttention &) const noexcept;
};

} // namespace vulformer
