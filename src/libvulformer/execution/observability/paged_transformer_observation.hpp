#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/architectures/paged_transformer/common/paged_transformer_request_handle.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/model_execution_task_identity.hpp"
#include "kv/cpu_kv_page_manager.hpp"
#include "kv/kv_block_codec.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/vulkan_provider/vulkan_kv_compactor.hpp"
#endif

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vulformer {

enum class PagedTransformerMultiRequestLifecycle {
  Created,
  Running,
  Stopping,
  Stopped
};

enum class PagedTransformerMultiRequestPhase {
  Pending,
  Prefill,
  Decode,
  Executing,
  ResultWaiting,
  Cancelled
};

// Read-only scheduling metadata from one coordinator turn. Request/job IDs
// correlate this publication without retaining request, KV, or device leases.
struct PagedTransformerSchedulingObservation {
  struct Chunk {
    std::uint64_t job = 0;
    ServingJobKind role = ServingJobKind::PrefillChunk;
    int token_begin = 0;
    int token_rows = 0;
    std::optional<std::uint64_t> unit;
    bool planning = false;
    bool ready = false;
    bool running = false;
    bool waiting_for_placement = false;
    bool waiting_for_attention = false;
    bool attention_return_ready = false;
    // Descriptive observation only; the legacy waiting boolean also covers
    // whole GPU spans, not just attention. Empty means no deferred completion.
    std::string_view completion_wait;
  };
  struct MtpAutoDraft {
    std::size_t target_tokens = 0;
    std::optional<std::size_t> previous_target_tokens;
    std::optional<double> mean_accepted_tokens;
  };
  struct Request {
    PagedTransformerMultiRequestHandle handle;
    PagedTransformerMultiRequestPhase phase = PagedTransformerMultiRequestPhase::Pending;
    std::size_t prompt_tokens = 0;
    std::size_t prefilled_tokens = 0;
    std::size_t generated_tokens = 0;
    std::size_t physical_claims = 0;
    bool cancellation_requested = false;
    bool waiting_for_kv_capacity = false;
    bool waiting_for_active_gpu_kv = false;
    bool progress_blocked = false;
    std::optional<MtpAutoDraft> mtp_auto_draft;
    std::vector<std::optional<Chunk>> chunks;
  };
  struct Traversal {
    struct Member {
      PagedTransformerMultiRequestHandle request;
      std::uint64_t job = 0;
    };
    std::uint64_t id = 0;
    std::vector<Member> members;
  };
  // A live scheduler claim's packed input layout. This counts a held claim
  // until retirement, including time before GPU submission or during a
  // deferred CPU continuation. Slots can be reused in a later observation.
  struct PhysicalClaim {
    struct Member {
      PagedTransformerMultiRequestHandle request;
      std::optional<std::uint64_t> job;
      std::uint64_t unit = 0;
      int token_begin = 0;
      int packed_row_begin = 0;
      int packed_row_count = 0;
    };
    std::size_t slot = 0;
    bool whole_decode = false;
    int rows = 0;
    std::vector<Member> members;
  };

  std::uint64_t epoch = 0;
  std::uint64_t sequence = 0;
  std::chrono::steady_clock::time_point captured_at;
  std::chrono::system_clock::time_point captured_wall_time;
  ModelInstanceAuthority model_instance;
  std::size_t physical_rows = 0;
  std::size_t backing_rows = 0;
  // Published shared verification reserve, not a request-slot/GEMM capacity.
  std::size_t mtp_attention_rows = 0;
  std::uint64_t stop_the_world_count = 0;
  std::uint64_t width_change_count = 0;
  PagedTransformerMultiRequestLifecycle lifecycle = PagedTransformerMultiRequestLifecycle::Created;
  std::size_t pending = 0;
  std::size_t executing = 0;
  std::size_t unit_starts_ready = 0;
  std::size_t operations_ready = 0;
  struct Outcomes {
    std::uint64_t submission_attempts = 0;
    std::uint64_t admitted = 0;
    std::uint64_t capacity_rejections = 0;
    std::uint64_t completed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t prefill_tokens = 0;
    std::uint64_t generated_tokens = 0;
    std::uint64_t decode_steps = 0;
    std::uint64_t maximum_physical_members = 0;
  } outcomes;
  std::vector<Request> requests;
  // The smallest and largest of the latest published drafts for live requests.
  std::optional<std::pair<std::size_t, std::size_t>> mtp_draft_token_range;
  std::uint64_t mtp_verification_rounds = 0;
  std::uint64_t mtp_accepted_draft_tokens = 0;
  // Empty on CPU-only execution. A logical traversal may have no live
  // physical batch at capture, including during CPU attention.
  std::vector<Traversal> traversals;
  std::vector<PhysicalClaim> physical_claims;
  struct CohortMemberRows {
    int rows = 0;
    ServingJobKind kind = ServingJobKind::DecodeStep;
  };
  struct CohortRows {
    std::vector<CohortMemberRows> members;
    bool maintenance_drain = false;
  };
  std::vector<CohortRows> submitted_cohorts;
  ServingGpuCohortPlan cohort_plan;
  std::string_view cohort_plan_source;
  std::size_t cpu_attention_reserved_rows = 0;
  // These values have their own runtime-owner sampling points. Optional
  // values are absent when the owner is busy; no runtime lock is awaited.
  std::optional<CpuAsyncExecutionRuntimeSnapshot> cpu_executor;
  // Selected CPU weight layers, independent of CPU KV capacity/residency.
  std::size_t cpu_dense_layers_assigned = 0;
  struct CpuKvPool {
    int layers = 0;
    std::optional<KvBlockFormat> key_format;
    std::optional<KvBlockFormat> value_format;
    std::optional<CpuKvPageManager::PoolObservation> storage;
  };
  std::optional<CpuKvPool> cpu_kv_pool;
  std::optional<std::uint64_t> cpu_kv_token_layer_entries;
#ifdef VULFORMER_ENABLE_VULKAN
  struct GpuResource {
    std::uint64_t runtime_id = 0;
    int device = 0;
    std::string name;
    std::size_t dense_layers_assigned = 0;
    std::uint64_t configured_model_limit_bytes = 0;
    std::size_t request_slot_capacity = 0;
    std::size_t request_workspace_capacity_bytes = 0;
    std::size_t transfer_staging_capacity_bytes = 0;
    std::uint32_t selected_heap = 0;
    std::optional<TransformerVulkanResourceObservation> backend;
    std::optional<VulkanHeapBudgetSnapshot> heap_budget;
    std::optional<SingleGpuRetainedCommandCache::Statistics> command_cache;
    std::uint64_t device_local_peak_bytes = 0;
  };
  std::vector<GpuResource> gpu_resources;
  struct GpuKvPool {
    std::uint64_t runtime_id = 0;
    std::uint64_t defragmentations = 0;
    std::size_t tokens_per_page = 0;
    std::optional<KvBlockFormat> key_format;
    std::optional<KvBlockFormat> value_format;
    std::optional<VulkanKvRegistryLayoutSnapshot> layout;
    std::size_t prefill_width_workspace_bytes = 0;
    bool maintenance_supported = false;
    std::optional<VulkanKvCompactor::MaintenanceObservation> maintenance;
  };
  std::vector<GpuKvPool> gpu_kv_pools;
#endif
};

#ifdef VULFORMER_ENABLE_VULKAN
// The caller keeps the selected detached layout alive. An exact range may
// never read a different sample or ask the registry to fill omitted records.
inline constexpr std::size_t maximum_kv_observation_range_records = 512;
inline std::optional<std::span<const VulkanKvRegistryLayoutSnapshot::Range>>
observed_kv_range_records(const VulkanKvRegistryLayoutSnapshot &layout,
                       std::size_t buffer, std::size_t begin,
                       std::size_t count) {
  if (buffer >= layout.buffers.size() || !count ||
      count > maximum_kv_observation_range_records)
    return std::nullopt;
  const auto &source = layout.buffers[buffer];
  if (begin > source.retained_count || count > source.retained_count - begin)
    return std::nullopt;
  return std::span<const VulkanKvRegistryLayoutSnapshot::Range>(layout.retained_ranges)
      .subspan(source.retained_begin + begin, count);
}
#endif

} // namespace vulformer
