#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/architectures/paged_transformer/common/compiled_decode_program_provider.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "execution/protocol/model_execution_protocol.hpp"
#include "execution/protocol/transformer_output_demand.hpp"
#include "execution/vulkan_provider/physical_attention_bridge.hpp"
#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "execution/vulkan_provider/quantized_vulkan_gemm.hpp"
#include "execution/vulkan_provider/single_gpu_transformer_unit.hpp"
#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "execution/vulkan_provider/vulkan_expert_batch.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "place.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vulformer {

struct DenseTransformerImageEmbedding;

class VulkanRuntime;
class RequestSamplerState;
class TransformerVulkanBackend;
struct TransformerVulkanServiceAllocation;
class TransformerRecurrentStep;
class TransformerExpertResidencyPlan;
class TransformerMlaResidencyPlan;
class TransformerRoutedWorkspacePlan;
class TransformerDecodeWorkspacePlan;
class PreparedDenseTransformerUnit;
class VulkanKvRequestReservation;
class VulkanKvFixedBufferRegistry;
class VulkanKvMovementStaging;
class VulkanKvWeightReadLease;
class VulkanKvBufferRoleChange;

// Enumerate exactly the retained model roles visited by the common resident
// constructor, before allocating any Vulkan storage. One logical role may
// reference two source payloads (MXFP4 blocks and scales).
std::vector<FixedWeightResidentSourceRole>
transformer_vulkan_resident_source_roles(
    const TransformerVulkanExecutionProfile &profile,
    std::size_t maximum_batch_rows);

// Retains a submitted layer, local span, head or input predecessor until its
// exact backend completion publishes outputs and retires execution resources.
class TransformerVulkanLayerBatchCompletionAuthority {
public:
  TransformerVulkanLayerBatchCompletionAuthority() noexcept;
  TransformerVulkanLayerBatchCompletionAuthority(
      const TransformerVulkanLayerBatchCompletionAuthority &) = delete;
  TransformerVulkanLayerBatchCompletionAuthority &
  operator=(const TransformerVulkanLayerBatchCompletionAuthority &) = delete;
  TransformerVulkanLayerBatchCompletionAuthority(
      TransformerVulkanLayerBatchCompletionAuthority &&) noexcept;
  TransformerVulkanLayerBatchCompletionAuthority &
  operator=(TransformerVulkanLayerBatchCompletionAuthority &&) noexcept;
  ~TransformerVulkanLayerBatchCompletionAuthority();
  explicit operator bool() const noexcept;

private:
  struct Impl;
  explicit TransformerVulkanLayerBatchCompletionAuthority(
      std::unique_ptr<Impl>) noexcept;
  std::unique_ptr<Impl> impl_;
  friend class TransformerVulkanBackend;
};

// Owns the two outer device arenas. Typed model/shared inventories own their
// subranges; this plan supplies the same whole-buffer declaration to heap
// admission and actual TensorArena construction.
class TransformerVulkanArenaPlan {
public:
  enum class Role : std::size_t { Resident, SharedWorkspace };
  TransformerVulkanArenaPlan(std::size_t resident_bytes,
                             std::size_t shared_bytes,
                             std::size_t shared_segment_bytes = 0)
      : bytes_{resident_bytes, shared_bytes}, resident_bytes_{resident_bytes},
        shared_segment_bytes_(shared_segment_bytes) {}
  TransformerVulkanArenaPlan(std::vector<std::size_t> resident_bytes,
                             std::size_t shared_bytes,
                             std::size_t shared_segment_bytes = 0,
                             std::size_t resident_segment_bytes = 0);
  // Logical slots retain layer indexing; an unselected CPU layer has no
  // physical buffer and contributes zero to the allocation count.
  std::size_t resident_buffer_count() const noexcept {
    return resident_bytes_.size();
  }
  std::size_t resident_group_bytes(std::size_t group) const {
    return resident_bytes_.at(group);
  }
  std::size_t resident_physical_buffer_count(std::size_t group) const noexcept {
    const auto bytes = resident_bytes_[group];
    return bytes ? (resident_segment_bytes_
                        ? 1 + (bytes - 1) / resident_segment_bytes_
                        : 1)
                 : 0;
  }
  std::size_t resident_physical_buffer_bytes(std::size_t group,
                                             std::size_t segment) const {
    if (segment >= resident_physical_buffer_count(group))
      throw std::out_of_range("resident physical segment is invalid");
    return resident_segment_bytes_
               ? std::min(resident_segment_bytes_,
                          resident_bytes_[group] - segment * resident_segment_bytes_)
               : resident_bytes_[group];
  }
  // Bind the prepared storage views of a replacement before publication.
  std::unique_ptr<TensorArena> assemble_shared_workspace(
      const VulkanRuntime &runtime,
      std::vector<std::shared_ptr<TensorStorage>> storages) const;
  std::size_t shared_buffer_count() const noexcept {
    return shared_segment_bytes_ && bytes_[1]
               ? 1 + (bytes_[1] - 1) / shared_segment_bytes_
               : 1;
  }
  std::size_t shared_segment_bytes() const noexcept {
    return shared_segment_bytes_;
  }
  std::size_t resident_segment_bytes() const noexcept {
    return resident_segment_bytes_;
  }
  std::size_t shared_group_bytes(std::size_t group) const;
  VulkanBufferAllocationRequirement
  allocation_requirement(const VulkanRuntime &runtime, Role role,
                         std::size_t resident_group = 0,
                         std::size_t resident_segment = 0) const;
  std::unique_ptr<TensorArena>
  allocate(const std::shared_ptr<VulkanRuntime> &runtime, Role role,
           std::size_t resident_group = 0) const;
  std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
  shared_workspace_requirements(const VulkanRuntime &runtime) const;
  // Bind the same layout to device ranges supplied by the workspace owner.
  // Each storage retains its range for the lifetime of its tensor views.
  std::unique_ptr<TensorArena> bind_shared_workspace(
      const VulkanRuntime &runtime,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> ranges) const;

private:
  std::array<std::size_t, 2> bytes_;
  std::vector<std::size_t> resident_bytes_;
  std::size_t shared_segment_bytes_ = 0;
  std::size_t resident_segment_bytes_ = 0;
  std::size_t bytes(Role role, std::size_t resident_group) const;
  std::size_t shared_backing_bytes(const VulkanRuntime &runtime,
                                   std::size_t group) const;
  static std::size_t shared_workspace_alignment(const VulkanRuntime &runtime);
  static constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                                vk::BufferUsageFlagBits::eTransferSrc |
                                vk::BufferUsageFlagBits::eTransferDst;
  static constexpr auto properties = vk::MemoryPropertyFlagBits::eDeviceLocal;
};

class TransformerModelUploadStagingPlan;
class TransformerPackedTransientPlan;

// Selected before backend construction; never read from a process environment.
enum class TransformerVulkanProgramConcurrency {
  Serialized,
  TwoLiveExperimental,
};

struct TransformerVulkanColdWeightPlan {
  // Both startup planning and serving consult the same cold upload limit.
  static bool supports(const TransformerExecutionConfig &config) noexcept;

  std::shared_ptr<const TransformerVulkanArenaPlan> arenas;
  QuantizedVulkanCacheLimits packed_cache;
};

struct TransformerPrefillWorkspaceShape {
  static constexpr std::size_t pressure_row_limit = 64;
  static constexpr std::size_t minimum_row_limit = 1;
  static constexpr std::size_t parallel_conversion_minimum_rows = 512;

  std::size_t request_rows;
  std::size_t batch_rows;
  bool serial_native;
  bool serial_tiled;

  static TransformerPrefillWorkspaceShape configured(
      std::size_t request_rows, std::size_t physical_rows,
      std::size_t batch_members, bool serial_native, bool serial_tiled);
  TransformerPrefillWorkspaceShape pressure(
      std::size_t minimum_prefill_rows = minimum_row_limit) const noexcept;
  std::optional<TransformerPrefillWorkspaceShape> next_smaller(
      std::size_t minimum_prefill_rows = minimum_row_limit,
      std::size_t maximum_prefill_rows = 0) const noexcept;
  bool operator==(const TransformerPrefillWorkspaceShape &) const = default;
};

struct TransformerVulkanBackendLimits {
  std::size_t request_slots = 0;
  std::size_t maximum_rows = 0;
  std::size_t maximum_batch_members = 0;
  std::size_t maximum_batch_rows = 0;
  std::size_t preparation_lanes = 1;
  std::size_t finalization_lanes = 1;
  // Bounds submitted/executing physical layer WAVEs independently of the
  // lanes that construct them. Zero is never valid in a resolved plan.
  std::size_t submitted_wave_window = 1;
  std::size_t resident_buffers = 0;
  std::size_t resident_bytes = 0;
  std::size_t weight_source_bytes = 0;
  std::size_t weight_resident_device_bytes = 0;
  std::size_t model_construction_peak_device_bytes = 0;
  std::size_t bf16_source_bytes = 0;
  std::size_t bf16_resident_device_bytes = 0;
  std::size_t request_workspace_bytes = 0;
  // Separates one arena's bound from the aggregate retained by all live slots.
  std::size_t maximum_per_request_workspace_bytes = 0;
  std::size_t maximum_request_workspace_bytes = 0;
  // Token upload and selected terminal-output staging for occupied slots.
  std::size_t maximum_per_request_transfer_staging_bytes = 0;
  std::size_t maximum_request_transfer_staging_bytes = 0;
  std::size_t prepared_transfers = 0;
  std::size_t selector_members = 0;
  std::size_t selector_rows = 0;
  std::size_t selector_tracked_buckets = 0;
  VulkanExpertBatchCapacity expert_batch;
  std::size_t expert_batch_host_staging_bytes = 0;
  // Host-visible Vulkan copy ranges retained by packed routed cohort banks.
  std::size_t expert_batch_transfer_staging_bytes = 0;
  QuantizedVulkanCacheLimits packed_cache;
  QuantizedVulkanGemmLimits packed_gemm;
  SingleGpuTransformerUnitResources unit_resources;
  // Cold compiled preparation retains every layer until command recording.
  // This aggregate comes from the same resolved per-layer query inventory.
  std::size_t compiled_timestamp_query_pairs = 0;
  // Maximum resident-attention dispatch count for one layer/member. Summary
  // storage cells include every head; a head-batched dispatch owns one pair.
  std::size_t resident_attention_timestamp_query_pairs = 0;
  PhysicalAttentionBridgePoolLimits attention_bridge;
  // CPU attention returns only Context. Its independent fixed buffer lets
  // the pre Q/K/V bridge and decode workspace retire after D2H.
  PhysicalAttentionBridgePoolLimits cpu_return_context_bridge;
  // The validated constructor consumes this same resolved expert inventory.
  std::shared_ptr<const TransformerExpertResidencyPlan> expert_residency;
  std::shared_ptr<const TransformerMlaResidencyPlan> mla_residency;
  // The routed workspace owner defines shared ranges, per-bank staging and
  // their selected physical allocation requirements.
  std::shared_ptr<const TransformerRoutedWorkspacePlan> routed_workspace_plan;
  // The retained decode plan owns device ranges and separate coherent mapped
  // buffers for both admission and actual program construction.
  std::shared_ptr<const TransformerDecodeWorkspacePlan> decode_workspace_plan;
  // The model-resident root walk owns the simultaneous cold upload groups.
  std::shared_ptr<const TransformerModelUploadStagingPlan> model_upload_staging;
  // Required private packed buffers reuse the allocation owner; shared banks
  // are already charged by their own retained workspace plans.
  std::shared_ptr<const TransformerPackedTransientPlan> packed_transient_plan;
  // The physical owner derives all reusable layer command/claim scratch.
  std::shared_ptr<const SingleGpuLayerBatchResourcePlan> layer_batch_resources;
  std::shared_ptr<const TransformerVulkanArenaPlan> arenas;
  // Construction-time grouping only; numerical providers and source roots are
  // unchanged.
  bool partition_resident_buffers = false;
  // Physical descriptor-range grouping does not authorize weight reload or
  // reuse model-weight buffers as KV backing.
  bool physical_resident_groups = false;
  // Native source-to-resident identity map, retained before any model weight
  // buffer is allocated. Later fixed placement uses the same checked map.
  std::shared_ptr<const FixedWeightSourceManifest> fixed_weight_sources;
  // The current whole-GPU native route resolves its public source-name rules
  // before construction; mixed projection will replace this full-GPU case.
  std::shared_ptr<const FixedWeightPlacementPlan> fixed_weight_plan;
  // Source-rule decisions resolved to construction roles before upload.
  std::shared_ptr<const std::vector<FixedWeightPlace>> fixed_weight_resident_places;
  // Native selected-device ceiling. Zero leaves direct backend construction
  // bounded only by the runtime's physical heap budget.
  std::size_t selected_device_memory_limit_bytes = 0;
  // Native startup retains the selected cold service inventory. Direct backend
  // callers may leave it absent; their service resolves the same owner once.
  std::shared_ptr<const TransformerVulkanServiceAllocation> service_allocation;
  // The exact page geometry used by capacity planning and constructor
  // revalidation. Native services supply their selected geometry explicitly.
  std::size_t kv_tokens_per_page = 16;
  // Zero selects the shared recording default during capacity planning.
  std::size_t kv_command_capacity_granularity_pages = 0;
  // Recording lookup bounds affect host/driver command retention, not arena
  // workspace planning. Zero resolves through each recording owner's default.
  std::size_t gemm_command_cache_entries = 0;
  std::size_t attention_command_cache_entries = 0;
  TransformerVulkanProgramConcurrency program_concurrency =
      TransformerVulkanProgramConcurrency::Serialized;
  // Complete packed activation/converted-input banks, charged in the shared
  // arena before any KV-pool grant. A prepared segment can retain the second
  // bank even when only one request slot is admitted.
  std::size_t shared_core_banks = 1;
  // Explicit GPIP experiment: compose an eligible multi-member layer into
  // one retained command, using the already charged bank/bridge inventory.
  bool multi_member_layer_composition = false;
  // Independent prefill scheduling also supports the ordinary per-layer
  // route. The separately charged complete-span option below is narrower.
  bool independent_prefill_overlap = false;
  // Retain a multi-slot same-device prefill across all of its layers. The
  // additional bridge program and its command generations belong to this
  // plan, not to the ordinary independent-prefill scheduling switch.
  bool multislot_retained_prefill = false;
  // One retained program bridge plus one transient attention cohort per
  // simultaneously admitted local span, charged before service startup.
  bool unified_local_spans = true;
  // Reversible PREF6 comparison, resolved before backend construction.
  bool prefill_attention_row_batch = false;
  // Selected only for the compiled prefill candidate. One coherent storage
  // backing holds a disjoint parameter slice per request slot and layer.
  // Model-derived invocation capacity; never a user-selected execution policy.
  bool query_output_gate = false;
  std::size_t recurrent_core_stages = 0;
  bool separate_recurrent_gates = false;
  bool qwen4_argument_stages = false;
  std::size_t qwen4_sparse_pages = 0;
  bool qwen4_packed_projections = false;
  std::size_t qwen4_packed_draft_streams = 0;
  bool prefill_compiled_parameter_bank = false;
  std::size_t prefill_compiled_parameter_layers = 0;
  // Derived row capacity of the source-selected LongRoPE end tail. Zero for
  // ordinary rotary tables; this is metadata geometry, not a user override.
  std::size_t prefill_compiled_rotary_rows = 0;
  // Packed invocation metadata remains sized for the largest prepared layout.
  std::size_t stable_slot_argument_rows = 0;
  // Model planning supplies the exact vocabulary for initialized sampler
  // parameters/masks/results. Hidden-output services leave this zero, as may
  // an incomplete raw resource query.
  std::size_t sampling_vocabulary_size = 0;
  // Immutable service head; acquisition and capacity consume the same demand.
  DenseTransformerOutputDemand output_demand =
      DenseTransformerOutputDemand::FullLogits;
  bool dynamic_execution_slots = false;
  bool serial_prefill_input_conversion = false;
  bool serial_tiled_prefill_input_conversion = false;
  // Model-resident generated IDs must cover every planned execution width.
  std::size_t resident_mla_rows = 0;
  bool register_switchable_workspace = false;
  bool uses_shared_prefill_input_conversion() const noexcept {
    return dynamic_execution_slots || serial_prefill_input_conversion;
  }
  bool uses_shared_tiled_input_conversion() const noexcept {
    return dynamic_execution_slots || serial_tiled_prefill_input_conversion;
  }
  std::size_t shared_kv_workspace_roots(const VulkanRuntime &runtime) const;
  std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
  shared_kv_workspace_requirements(const VulkanRuntime &runtime) const;
  bool owns_finalization_workspace = true;
  bool owns_compiled_epilogue = true;
  // The serving consumer reads one vocabulary row per finalizing request.
  // Direct backend callers retain full rows unless their plan opts in.
  bool sampling_only_logits = false;
  std::size_t maximum_sampled_logit_rows = 1;
  // Fixed across live width changes and independent of vocabulary scratch.
  std::size_t qwen4_target_feedback_rows = 0;
  // One admitted slot's normalized target rows for the next draft. The
  // stable backing has the same lifetime as the slot group across resizing.
  std::optional<TensorDesc> mtp_seed_slot;
  std::size_t sampled_logit_rows_limit() const noexcept {
    return sampling_only_logits ? maximum_sampled_logit_rows : 0;
  }
  DenseTransformerOutputDemand workspace_output_demand() const noexcept {
    return owns_finalization_workspace ? output_demand
                                       : DenseTransformerOutputDemand::None;
  }
  DenseTransformerOutputDemand compiled_workspace_output_demand() const noexcept {
    return owns_compiled_epilogue ? workspace_output_demand()
                                  : DenseTransformerOutputDemand::None;
  }
  // Complete resident layouts for layers whose selected startup owner is CPU.
  // Physical allocation is deferred until a coordinator selects a GPU layer.
  std::shared_ptr<const TransformerVulkanColdWeightPlan> cold_weight_layout = nullptr;
  std::shared_ptr<const std::vector<bool>> weight_offload_pinned_layers = nullptr;
};

struct TransformerVulkanDeviceMemoryRequirement {
  std::size_t model_construction_peak_bytes = 0;
  std::size_t execution_peak_bytes = 0;
  std::size_t required_bytes = 0;
  // Selected execution backing, separate from retained weights and their
  // reload staging. Some workspace roles can have the same size in both modes.
  std::size_t execution_workspace_bytes = 0;
};

struct TransformerVulkanPrefillWorkspaceModes {
  struct DataThresholds {
    std::uint64_t pressure_bytes;
    std::uint64_t recovery_bytes;
    static std::optional<DataThresholds> for_budget(
        std::uint64_t usable, std::uint64_t normal_workspace,
        std::uint64_t compact_workspace) noexcept;
  };
  struct Layout {
    TransformerVulkanBackendLimits limits;
    TransformerVulkanDeviceMemoryRequirement memory;
    std::size_t shared_heap_bytes = 0;
    std::optional<DataThresholds> data_thresholds = std::nullopt;
    std::size_t slot_pool_bytes = 0;
    std::size_t slot_staging_heap_bytes = 0;
    std::size_t width() const noexcept { return limits.maximum_batch_rows; }
  };
  // Descending, immutable after backend construction and heap pricing.
  std::vector<Layout> layouts;
  std::size_t minimum_prefill_rows = TransformerPrefillWorkspaceShape::minimum_row_limit;
  std::size_t maximum_prefill_rows = 0;
  const Layout *layout(std::size_t rows) const noexcept;
  const Layout *narrower(std::size_t rows) const noexcept;
  const Layout *wider(std::size_t rows) const noexcept;
};

// Describes the exact device-buffer subranges owned by one live production
// post-attention scratch-bank claim.
struct TransformerVulkanPostAttentionScratchRange {
  std::uint64_t input_storage_identity = 0;
  std::size_t input_offset_bytes = 0;
  std::size_t input_size_bytes = 0;
  std::uint64_t output_storage_identity = 0;
  std::size_t output_offset_bytes = 0;
  std::size_t output_size_bytes = 0;
};

// Resource gauges copied under the backend's metadata mutex. This view has
// no cache entries, driver probes, or lower-owner leases.
struct TransformerVulkanResourceObservation {
  std::size_t resident_bytes = 0;
  std::size_t weight_bytes = 0;
  std::size_t request_slots_in_use = 0;
  std::size_t request_workspace_bytes = 0;
  std::size_t request_workspace_peak_bytes = 0;
  std::uint64_t activation_d2h_bytes = 0;
  std::uint64_t activation_h2d_bytes = 0;
};

struct TransformerVulkanBackendSnapshot {
  bool ready = false;
  bool secondary_phase_commands = false;
  bool evaluation_primary_commands = false;
  bool evaluation_inline_primary_commands = false;
  bool fused_residual_rmsnorm = false;
  bool fused_silu_down_conversion = false;
  std::size_t diagnostic_timestamp_query_pairs = 0;
  std::size_t occupied_request_slots = 0;
  std::size_t request_workspace_bytes = 0;
  std::size_t shared_core_banks = 0;
  std::vector<std::uint64_t> shared_core_bank_preparations;
  std::uint64_t compiled_prefill_layer_rows = 0;
  std::size_t peak_request_workspace_bytes = 0;
  std::size_t decode_mapped_staging_bytes = 0;
  std::size_t retained_cpu_attention_workspace_bytes = 0;
  std::size_t peak_retained_cpu_attention_workspace_bytes = 0;
  std::size_t resident_buffers = 0;
  std::size_t resident_bytes = 0;
  std::size_t weight_source_bytes = 0;
  std::size_t weight_resident_device_bytes = 0;
  std::uint64_t immutable_upload_operations = 0;
  std::uint64_t immutable_upload_batches = 0;
  std::uint64_t immutable_upload_bytes = 0;
  std::uint64_t weight_reload_bytes = 0;
  std::uint64_t bf16_upload_operations = 0;
  std::uint64_t bf16_source_bytes = 0;
  std::uint64_t bf16_resident_device_bytes = 0;
  std::uint64_t bf16_source_identity_digest = 0;
  std::uint64_t bf16_destination_identity_digest = 0;
  std::uint64_t bf16_latest_generation = 0;
  std::uint32_t bf16_source_representation_revision = 0;
  std::uint32_t bf16_device_representation_revision = 0;
  std::uint64_t token_upload_operations = 0;
  std::uint64_t token_upload_bytes = 0;
  std::uint64_t device_token_feedback_inputs = 0;
  std::uint64_t device_token_host_input_seeds = 0;
  std::uint64_t future_token_uploads_prepared = 0;
  std::uint64_t future_token_uploads_submitted_after_predecessor = 0;
  std::uint64_t future_token_uploads_consumed = 0;
  std::uint64_t selected_activation_d2h_operations = 0;
  std::uint64_t compiled_span_activation_downloads = 0;
  // Submitted exports that retain their source slot until boundary completion.
  std::uint64_t selected_activation_d2h_deferred_submissions = 0;
  std::uint64_t selected_activation_h2d_deferred_submissions = 0;
  std::uint64_t selected_activation_d2h_bytes = 0;
  std::uint64_t selected_activation_h2d_operations = 0;
  std::uint64_t selected_activation_h2d_bytes = 0;
  std::uint64_t selected_cpu_dense_attention_h2d_operations = 0;
  std::uint64_t selected_cpu_dense_attention_h2d_bytes = 0;
  std::uint64_t selected_cpu_dense_attention_d2h_operations = 0;
  std::uint64_t selected_cpu_dense_attention_d2h_bytes = 0;
  std::uint64_t attention_input_d2h_operations = 0;
  std::uint64_t attention_input_d2h_bytes = 0;
  std::uint64_t attention_input_d2h_payload_bytes = 0;
  std::uint64_t attention_input_d2h_padding_bytes = 0;
  std::uint64_t attention_input_d2h_copy_regions = 0;
  std::uint64_t attention_input_d2h_fences = 0;
  std::uint64_t attention_output_h2d_operations = 0;
  std::uint64_t attention_output_h2d_logical_deliveries = 0;
  std::uint64_t attention_output_h2d_command_buffers = 0;
  std::uint64_t attention_output_h2d_bytes = 0;
  std::uint64_t attention_output_h2d_payload_bytes = 0;
  std::uint64_t attention_output_h2d_padding_bytes = 0;
  std::uint64_t attention_output_h2d_copy_regions = 0;
  std::uint64_t attention_output_h2d_fences = 0;
  PhysicalAttentionBridgeH2DPath attention_output_h2d_path =
      PhysicalAttentionBridgeH2DPath::Staging;
  std::uint32_t attention_output_h2d_memory_property_flags = 0;
  std::size_t attention_output_h2d_mapped_arena_bytes = 0;
  std::size_t attention_output_h2d_non_coherent_atom_size = 1;
  std::uint64_t attention_output_h2d_flush_ranges = 0;
  std::uint64_t attention_output_h2d_direct_write_nanoseconds = 0;
  std::uint64_t attention_output_h2d_flush_nanoseconds = 0;
  std::uint64_t committed_page_h2d_operations = 0;
  std::uint64_t committed_page_h2d_bytes = 0;
  std::uint64_t final_logit_d2h_operations = 0;
  std::uint64_t final_logit_d2h_bytes = 0;
  std::uint64_t selector_rounds = 0;
  std::uint64_t selector_multi_member_rounds = 0;
  std::uint64_t packed_pre_attention_batches = 0;
  std::uint64_t packed_pre_attention_logical_operations = 0;
  std::uint64_t packed_pre_attention_input_gather_commands = 0;
  std::uint64_t packed_pre_attention_direct_input_members = 0;
  std::uint64_t packed_pre_attention_direct_output_members = 0;
  std::uint64_t packed_pre_attention_output_scatter_commands = 0;
  std::uint64_t packed_post_attention_batches = 0;
  // Whole-layer command composition selected for two or more members.
  std::uint64_t composed_multi_member_layer_batches = 0;
  std::uint64_t compiled_multi_member_prefill_batches = 0;
  std::uint64_t composed_multi_member_decode_batches = 0;
  std::uint64_t unified_physical_prefill_evaluations = 0;
  std::uint64_t unified_physical_decode_evaluations = 0;
  std::uint64_t compiled_decode_span_layer_members = 0;
  std::uint64_t compiled_decode_span_program_builds = 0;
  std::uint64_t compiled_decode_span_program_hits = 0;
  std::uint64_t compiled_prefill_span_program_builds = 0;
  std::uint64_t compiled_prefill_span_program_hits = 0;
  std::size_t maximum_unified_physical_prefill_members = 0;
  std::size_t maximum_unified_physical_decode_members = 0;
  // Actual submitted/replayed mixed local programs, not offered concurrency.
  std::uint64_t mixed_token_row_evaluations = 0;
  std::uint64_t mixed_layer_span_builds = 0;
  std::uint64_t mixed_layer_span_replays = 0;
  std::size_t maximum_mixed_layer_span = 0;
  std::size_t maximum_mixed_prefill_members = 0;
  std::size_t maximum_mixed_decode_members = 0;
  std::size_t maximum_mixed_token_rows = 0;
  std::size_t maximum_mixed_minimum_role_members = 0;
  std::uint64_t unified_physical_span_settlement_generations = 0;
  std::uint64_t unified_physical_span_settlement_authorities = 0;
  std::uint64_t composed_singleton_prefill_layers = 0;
  std::uint64_t packed_post_attention_logical_operations = 0;
  std::size_t maximum_packed_attention_output_batch_rows = 0;
  // Aggregate decode tickets are request-scale dynamic values. Program builds
  // count a new exact slot/KV-reservation shape; hits reuse that cold identity.
  std::uint64_t dense_decode_program_builds = 0;
  // Actual whole-token/PLE embedding gathers consuming current token/output.
  std::uint64_t compiled_embedding_argument_frames = 0;
  // Actual cold cohort gathers, including local-span ingress predecessors.
  std::uint64_t cold_embedding_argument_frames = 0;
  // Ordinary request-private embedding and synchronous PLE gather use.
  std::uint64_t ordinary_embedding_argument_frames = 0;
  std::uint64_t ordinary_embedding_retained_reuses = 0;
  std::uint64_t ordinary_finalization_retained_reuses = 0;
  std::uint64_t routed_route_retained_reuses = 0;
  std::uint64_t routed_pointwise_retained_reuses = 0;
  std::uint64_t routed_merge_retained_reuses = 0;
  std::uint64_t routed_activation_retained_reuses = 0;
  std::array<std::uint64_t, 3> routed_shared_stage_retained_reuses{};
  std::uint64_t routed_host_activation_retained_reuses = 0;
  std::uint64_t routed_scalar_activation_retained_reuses = 0;
  std::uint64_t routed_final_residual_retained_reuses = 0;
  std::uint64_t routed_final_scalar_retained_reuses = 0;
  std::uint64_t routed_packed_projection_retained_reuses = 0;
  std::uint64_t routed_nonpacked_projection_retained_reuses = 0;
  // Actual argument-backed final-projection dispatches/tiles in built programs.
  std::uint64_t compiled_epilogue_argument_frames = 0;
  std::uint64_t compiled_argmax_argument_frames = 0;
  // Actual argument-backed final norms, independently of LM-head storage.
  std::uint64_t compiled_norm_argument_frames = 0;
  // Actual final softcap operations consuming current roots.
  std::uint64_t compiled_softcap_argument_frames = 0;
  // Actual argument-backed layer input norms, distinct from final norm.
  std::uint64_t compiled_layer_input_norm_argument_frames = 0;
  // Actual argument-backed Q/K and low-rank/latent pre-attention norms.
  std::uint64_t compiled_layer_pre_norm_argument_frames = 0;
  // Actual retained split/interleaved RoPE reads of selected current roots.
  std::uint64_t compiled_layer_rope_argument_frames = 0;
  // Actual argument-backed value-from-key unary copies in compiled layers.
  std::uint64_t compiled_layer_copy_argument_frames = 0;
  // Actual direct PLE prefix/post operations reading selected current frames.
  std::uint64_t compiled_layer_ple_argument_frames = 0;
  // Actual shared/hybrid pointwise stages consuming selected current roots.
  std::uint64_t compiled_layer_specialized_argument_frames = 0;
  // Actual grouped MLA/expert projection operations using current roots.
  std::uint64_t compiled_layer_grouped_argument_frames = 0;
  // Host-observed argument variants in compiled packed routed FFN stages.
  std::uint64_t compiled_layer_routed_argument_frames = 0;
  std::uint64_t compiled_layer_route_select_argument_frames = 0;
  std::uint64_t compiled_layer_route_merge_argument_frames = 0;
  // Actual selected layer-matrix argument dispatches/tiles, not bank retention.
  std::uint64_t compiled_layer_projection_argument_frames = 0;
  // Installed complete-M recurrent input/gate matrices, with member-local
  // core outputs. These are physical preparation observations, not timings.
  std::uint64_t recurrent_projection_batches = 0;
  std::uint64_t recurrent_projection_logical_members = 0;
  std::size_t maximum_recurrent_projection_rows = 0;
  // Actual complete-cohort residual/norm/activation/scalar argument dispatches.
  std::uint64_t compiled_layer_pointwise_argument_frames = 0;
  std::size_t maximum_dense_decode_program_members = 0;
  std::uint64_t dense_decode_program_hits = 0;
  // Currently retained command owners, including local-span generations.
  std::size_t retained_decode_command_generations = 0;
  std::uint64_t dense_decode_program_invalidations = 0;
  std::uint64_t cyclic_phase_invalidations = 0;
  // Host construction scopes; exclude device completion and warm replay.
  std::uint64_t dense_gpu_decode_build_us = 0;
  std::uint64_t cyclic_phase_build_us = 0;
  std::uint64_t cyclic_phase_queue_submissions = 0;
  std::uint64_t cyclic_ahead_pre_submissions = 0;
  std::uint64_t cyclic_completion_capacity_refusals = 0;
  std::uint64_t cyclic_ahead_mixed_admissions = 0;
  std::uint64_t cyclic_advance_capacity_grants = 0;
  std::uint64_t cyclic_advance_capacity_consumed = 0;
  std::uint64_t cyclic_workspace_capacity_loans = 0;
  std::uint64_t cyclic_phase_completion_waits = 0;
  std::uint64_t cyclic_deferred_service_members = 0;
  std::uint64_t cyclic_mixed_provider_batches = 0;
  std::uint64_t cyclic_float32_phase_reuses = 0;
  std::uint64_t cyclic_packed_phase_reuses = 0;
  // Successfully coalesced non-uniform member rows in the shaped attention owner.
  std::uint64_t cyclic_ragged_attention_cohort_preparations = 0;
  // Singleton dense GPU attention and post share the pre submission and its
  // completion instead of scheduling a second CPU provider completion.
  std::uint64_t cyclic_covering_gpu_layers = 0;
  // C1F keeps the exact one-row workspace/bridge owner across settled tokens.
  std::uint64_t cyclic_single_request_interval_retentions = 0;
  std::uint64_t cyclic_single_request_interval_reuses = 0;
  // Retained metadata follows physical workspace starts, never shape history.
  std::size_t cyclic_metadata_banks = 0;
  std::size_t cyclic_phase_cache_entries = 0;
  std::uint64_t dense_decode_compiled_hot_generations = 0;
  std::uint64_t dense_decode_ticket_members = 0;
  // Counts cold graph layer-members that contain one completed routed-MoE
  // dispatch. Hot replay plus this nonzero topology count proves that routing
  // was retained rather than replaced by the ordinary host continuation.
  std::uint64_t dense_decode_completed_routed_layer_members = 0;
  std::uint64_t dense_decode_direct_post_projection_batches = 0;
  std::uint64_t dense_decode_direct_post_projection_logical_operations = 0;
  std::uint64_t dense_decode_direct_routed_batches = 0;
  std::uint64_t dense_decode_direct_routed_members = 0;
  std::uint64_t dense_decode_direct_post_pointwise_batches = 0;
  std::uint64_t dense_decode_direct_post_pointwise_logical_operations = 0;
  std::uint64_t dense_decode_direct_input_rmsnorm_batches = 0;
  std::uint64_t dense_decode_direct_input_rmsnorm_logical_operations = 0;
  std::uint64_t dense_decode_direct_rope_batches = 0;
  std::uint64_t dense_decode_direct_rope_logical_operations = 0;
  std::uint64_t dense_decode_direct_attention_batches = 0;
  std::uint64_t dense_decode_direct_attention_logical_operations = 0;
  // Cold program construction counts consumers whose compatible INT16 input
  // conversion is supplied by an earlier projection in the ordered graph.
  std::uint64_t dense_decode_reused_converted_input_consumers = 0;
  std::uint64_t dense_decode_cpu_completion_attention_providers = 0;
  std::uint64_t dense_decode_covering_attention_providers = 0;
  std::uint64_t dense_decode_aggregate_settlement_generations = 0;
  std::uint64_t dense_decode_aggregate_settlement_authorities = 0;
  // Counts token graphs whose covering submission begins with the retained
  // complete-M embedding gather rather than a separate queue submission.
  std::uint64_t dense_decode_embedding_covered_submissions = 0;
  std::size_t post_attention_scratch_banks = 0;
  std::size_t active_post_attention_scratch_banks = 0;
  std::size_t maximum_active_post_attention_scratch_banks = 0;
  std::size_t selector_in_flight_rounds = 0;
  std::size_t selector_maximum_in_flight_rounds = 0;
  std::uint64_t layer_batch_begin_members = 0;
  std::uint64_t layer_batch_resume_members = 0;
  std::size_t active_gpu_cohorts = 0;
  std::size_t maximum_active_gpu_cohorts = 0;
  std::size_t submitted_wave_window = 0;
  std::uint64_t submitted_wave_admissions = 0;
  std::uint64_t submitted_wave_window_waits = 0;
  std::size_t preparation_lanes = 0;
  std::size_t command_pool_lanes = 0;
  std::size_t active_preparation_lanes = 0;
  std::size_t maximum_active_preparation_lanes = 0;
  std::uint64_t preparation_lane_waits = 0;
  std::size_t attention_bridge_banks = 0;
  std::size_t active_attention_bridge_banks = 0;
  std::size_t maximum_active_attention_bridge_banks = 0;
  std::size_t attention_bridge_capacity_waits = 0;
  std::size_t attention_bridge_cpu_attention_banks = 0;
  std::size_t attention_bridge_h2d_pending_banks = 0;
  std::size_t attention_bridge_post_consuming_banks = 0;
  std::uint64_t attention_bridge_member_settlements = 0;
  std::uint64_t readiness_notifications = 0;
  std::uint64_t attention_bridge_member_releases = 0;
  std::uint64_t attention_bridge_acquired_generations = 0;
  std::uint64_t attention_bridge_released_generations = 0;
  std::uint64_t attention_bridge_ready_cohorts = 0;
  std::uint64_t attention_bridge_device_storage_identity = 0;
  std::uint64_t attention_bridge_staging_storage_identity = 0;
  std::uint64_t attention_bridge_validated_transfer_operations = 0;
  std::uint64_t attention_bridge_validated_slice_sets = 0;
  std::uint64_t diagnostic_stage_rendezvous_layers = 0;
  std::uint64_t expert_route_operations = 0;
  std::uint64_t expert_physical_groups = 0;
  std::uint64_t expert_multi_request_groups = 0;
  std::uint64_t expert_physical_members = 0;
  std::uint64_t expert_physical_rows = 0;
  // Counts hybrid dense projections that actually used a multi-member GEMM.
  std::uint64_t hybrid_dense_multi_member_projections = 0;
  std::uint64_t expert_selected_d2h_operations = 0;
  std::uint64_t expert_selected_d2h_bytes = 0;
  std::uint64_t expert_selected_h2d_operations = 0;
  std::uint64_t expert_selected_h2d_bytes = 0;
  std::uint64_t expert_contribution_d2h_operations = 0;
  std::uint64_t expert_contribution_d2h_bytes = 0;
  std::uint64_t expert_merged_h2d_operations = 0;
  std::uint64_t expert_merged_h2d_bytes = 0;
  std::size_t expert_maximum_batch_rows = 0;
  std::uint64_t completed_layers = 0;
  std::uint64_t attention_submissions = 0;
  // Evaluation-wide GPU work has one CPU fence-waiting settlement; remaining
  // logical layers consume its typed covering completion in E02 order.
  std::uint64_t evaluation_waiting_layer_settlements = 0;
  std::uint64_t evaluation_covered_layer_settlements = 0;
  std::uint64_t packed_gemm_operations = 0;
  // Distinguishes physical complete-M operations from singleton packed work.
  std::uint64_t packed_gemm_multi_member_operations = 0;
  std::uint64_t packed_gemm_multi_member_members = 0;
  std::uint64_t packed_expert_gemm_operations = 0;
  // Settled projections that used the cohort's already planned GPU bridge pair.
  std::uint64_t packed_expert_borrowed_bridge_operations = 0;
  // Settled projections whose declared bias used an immutable resident copy.
  std::uint64_t packed_expert_resident_bias_operations = 0;
  std::uint64_t packed_expert_physical_groups = 0;
  std::uint64_t packed_expert_multi_request_groups = 0;
  std::uint64_t packed_expert_physical_members = 0;
  std::uint64_t packed_expert_physical_rows = 0;
  std::uint64_t packed_expert_chunks = 0;
  std::size_t packed_expert_maximum_batch_rows = 0;
  std::uint64_t packed_expert_input_d2h_operations = 0;
  std::uint64_t packed_expert_input_d2h_bytes = 0;
  std::uint64_t packed_expert_output_h2d_operations = 0;
  // Settled physical upload groups; logical member transfers remain separate.
  std::uint64_t packed_expert_output_h2d_batches = 0;
  // Exact residual covering completions; each member retains its own root.
  std::uint64_t packed_expert_output_residual_batches = 0;
  std::uint64_t packed_expert_output_h2d_bytes = 0;
  VulkanKernelId packed_expert_last_kernel =
      VulkanKernelId::QuantizedMxfp4Private4;
  std::uint64_t packed_expert_timestamp_operations = 0;
  std::uint64_t packed_expert_last_block_generation = 0;
  std::uint64_t packed_expert_last_scale_generation = 0;
  std::uint64_t cpu_expert_projection_fallbacks = 0;
  std::uint64_t packed_embedding_operations = 0;
  std::uint64_t split_half_rope_operations = 0;
  std::uint64_t interleaved_rope_operations = 0;
  QuantizedVulkanCacheSnapshot packed_cache;
  QuantizedVulkanGemmSnapshot packed_gemm;
};

// Keeps selected immutable GPU weights alive without publishing an executable
// backend. CPU-assigned roles remain with the source profile for a later
// mixed-region composition step.
class TransformerVulkanPreparedWeightResidency {
public:
  TransformerVulkanBackendSnapshot snapshot() const noexcept { return snapshot_; }
  const std::vector<std::string> &resident_roles() const noexcept {
    return resident_roles_;
  }
  std::span<const FixedWeightPlace> dense_layer_places() const noexcept {
    return dense_layer_places_;
  }
  std::span<const FixedWeightPlace>
  expert_places(std::size_t layer) const {
    return expert_layer_places_.at(layer);
  }
  FixedWeightPlace embedding_place() const noexcept { return embedding_place_; }
  FixedWeightPlace finalization_place() const noexcept {
    return finalization_place_;
  }
  const Place &device_place() const noexcept { return device_place_; }
  std::uint64_t runtime_identity() const noexcept { return runtime_identity_; }
  void require_runtime(const VulkanRuntime &runtime) const;

private:
  friend class TransformerVulkanBackend;
  std::shared_ptr<void> owner_;
  TransformerVulkanBackendSnapshot snapshot_;
  std::vector<std::string> resident_roles_;
  std::vector<FixedWeightPlace> dense_layer_places_;
  std::vector<std::vector<FixedWeightPlace>> expert_layer_places_;
  FixedWeightPlace embedding_place_ = FixedWeightPlace::Cpu;
  FixedWeightPlace finalization_place_ = FixedWeightPlace::Cpu;
  Place device_place_ = Place::local_cpu();
  std::uint64_t runtime_identity_ = 0;
};

struct TransformerVulkanPackedExpertBatchMember {
  ServingOperation operation;
  std::size_t row_begin = 0;
  std::span<const VulkanExpertSelectedRow> rows;
  ModelExecutionTensorBinding input;
  ModelExecutionTensorBinding bias;
  ModelExecutionTensorBinding output;
};

// The selected backend borrows one deferred-round CPU producer only while
// completing the exact routed cohort. The caller keeps this owner and every
// member binding alive until the synchronous expert result is returned.
struct TransformerSelectedCpuExpertDispatch {
  void *context = nullptr;
  void (*execute)(void *, std::size_t layer, std::size_t expert,
                  std::span<const TransformerVulkanPackedExpertBatchMember>) =
      nullptr;
  bool (*executes_on_gpu)(void *, std::size_t layer, std::size_t expert) =
      nullptr;

  explicit operator bool() const noexcept { return context && execute; }
};

struct TransformerVulkanSharedFfnBatchMember {
  ServingOperation operation;
  TensorHandle host_residual;
  TensorHandle host_normalized;
  std::size_t rows = 0;
};

// A selected shared FFN may be resident on a peer GPU. The routed owner
// retains each exact member until the peer returns its normalized dense term.
struct TransformerSelectedSharedFfnDispatch {
  void *context = nullptr;
  void (*execute)(void *, std::size_t layer,
                  std::span<const TransformerVulkanSharedFfnBatchMember>) =
      nullptr;

  explicit operator bool() const noexcept { return context && execute; }
};

// Retains one already selected member's merged host output until restoration.
// Grouping changes only upload completion, not its residual/predecessor order.
struct TransformerVulkanPackedOutputBatchMember {
  ServingOperation operation;
  ModelExecutionTensorBinding output;
};

TransformerVulkanBackendLimits plan_transformer_vulkan_backend(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, bool partition_resident_buffers = false);

TransformerVulkanBackendLimits plan_transformer_vulkan_backend(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_request_rows, std::size_t maximum_batch_members,
    std::size_t maximum_batch_rows, std::size_t finalization_lanes = 1,
    std::size_t preparation_lanes = 1, std::size_t submitted_wave_window = 0,
    bool partition_resident_buffers = false,
    const FixedWeightSourceManifest *fixed_weight_sources = nullptr,
    const FixedWeightPlacementPlan *fixed_weight_plan = nullptr,
    std::size_t kv_tokens_per_page = 16, std::size_t shared_core_banks = 1,
    bool multislot_retained_prefill = false, bool unified_local_spans = true,
    // Callers with a selected runtime pass its physical buffer limit. The
    // provisional no-runtime plan uses the shader's 32-bit element offset
    // ceiling; descriptor range is a separate constraint on each view.
    std::uint64_t maximum_physical_resident_buffer_bytes = UINT32_MAX,
    // A selected runtime supplies its actual storage-descriptor range. A
    // provisional plan uses the Vulkan minimum until a device is selected.
    std::uint64_t maximum_shared_descriptor_range_bytes = 128ULL * 1024ULL *
                                                          1024ULL,
    std::size_t kv_command_capacity_granularity_pages = 0,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits,
    bool dynamic_execution_slots = false,
    bool serial_prefill_input_conversion = false,
    bool serial_tiled_prefill_input_conversion = false,
    std::size_t resident_mla_rows = 0,
    bool sampling_only_logits = false,
    std::size_t maximum_sampled_logit_rows = 1,
    std::size_t qwen4_target_feedback_rows = 0);

// Project another funded width with the same immutable resident, transient
// and invocation-metadata inventory. Used by live width modes and startup
// placement scoring; does not allocate, select layers or change a live layout.
TransformerVulkanBackendLimits plan_transformer_vulkan_prefill_workspace_layout(
    const TransformerVulkanExecutionProfile &profile,
    const TransformerVulkanBackendLimits &limits,
    TransformerPrefillWorkspaceShape shape, bool fixed_placement);

// Soft placement charge for individually appended execution slots. Uses the
// same request and auxiliary workspace layouts as live registry growth; it
// neither allocates buffers nor changes the bootstrap/admission capacity.
std::size_t transformer_vulkan_added_slot_workspace_bytes(
    const TransformerVulkanExecutionProfile &profile,
    const TransformerVulkanBackendLimits &limits, const VulkanRuntime &runtime,
    std::size_t slots);
// The same pooled ranges plus separately allocated mapped/metadata/transfer
// storage charged to the selected device heap by actual slot preparation.
std::size_t transformer_vulkan_added_slot_device_heap_bytes(
    const TransformerVulkanExecutionProfile &profile,
    const TransformerVulkanBackendLimits &limits, const VulkanRuntime &runtime,
    std::size_t slots);

TransformerVulkanDeviceMemoryRequirement
transformer_vulkan_device_memory_requirement(
    const TransformerVulkanBackendLimits &limits);

// Resolves the bridge's actual coherent staging buffer against the selected
// runtime heap before applying a device-local service memory limit.
TransformerVulkanDeviceMemoryRequirement
transformer_vulkan_device_memory_requirement(
    const TransformerVulkanBackendLimits &limits, const VulkanRuntime &runtime);

// Selects whether the service can execute resident-attention dispatches whose
// per-tile timestamps must be represented by its immutable runtime query pool.
enum class TransformerVulkanResidentAttentionTiming {
  Excluded,
  Included,
};

std::size_t transformer_vulkan_diagnostic_timestamp_query_pairs(
    const TransformerVulkanBackendLimits &limits, bool stage_rendezvous = false,
    TransformerVulkanResidentAttentionTiming resident_attention =
        TransformerVulkanResidentAttentionTiming::Included);

enum class TransformerVulkanLayerResume {
  Completed,
  Cancelled,
  AwaitingAdmission
};

enum class TransformerVulkanPostAdmission { Direct, Coordinator };

// Request-local identity and row demand at cyclic resource admission/post.
// This is not a semantic layer ticket; successor work still requires E02.
struct TransformerVulkanCyclicRequest {
  ModelExecutionRequestId request;
  std::uint64_t epoch = 0;
  std::size_t rows = 0;
};

// Carries one architecture-resolved layer into the common compiled-program
// owner. Family code resolves normalization, bias, rotary, and attention policy
// before constructing this view; the backend owns only physical compilation.
struct TransformerVulkanDecodeLayerView {
  ServingOperation operation;
  std::size_t layer = 0;
  std::span<const int> positions;
  GpuResidentTransformerAttentionPlan gpu_attention;
  // CPU compilation borrows the same canonical semantic preparation. Exactly
  // one physical attention arm is selected by the cold compiler.
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> cpu_attention;
  // A lent cyclic successor reserves its CPU provider identity while the
  // immutable plan is still owned by the physical caller. Compiled-only
  // descriptors continue to receive their identities from the cohort owner.
  CpuExecutionGroupIdentity attention_group;
  std::shared_ptr<TransformerRecurrentStep> recurrent_step;
  std::shared_ptr<TransformerRecurrentStep> qwen4_auxiliary_step;
  std::shared_ptr<const std::vector<std::int64_t>> qwen4_ple_tokens;
};

struct TransformerVulkanLayerBatchMember {
  ServingOperation operation;
  std::size_t layer = 0;
  std::span<const int> positions;
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> attention;
  std::shared_ptr<CpuAsyncExecutionRuntime> cpu_runtime;
  CpuExecutionGroupIdentity attention_group;
  // Present only for GPU-resident semantic plans; CPU and GPU arms are
  // validated as mutually exclusive before backend preparation.
  std::optional<GpuResidentTransformerAttentionPlan> gpu_attention;
  std::atomic<bool> *cancellation_requested = nullptr;
  std::uint64_t physical_cohort_serial = 0;
  // Borrowed from the same immutable traversal plan as this operation. This
  // identifies one exact next layer without publishing its semantic ticket.
  std::optional<TransformerVulkanDecodeLayerView> successor;
  // Architecture attention units publish the residual to their separately
  // owned expert/PLE continuation; retained post must not execute that tail.
  bool separate_routed_continuation = false;
  std::shared_ptr<TransformerRecurrentStep> recurrent_step;
  TensorHandle parallel_input_conversion_scratch;
  std::shared_ptr<TransformerRecurrentStep> qwen4_auxiliary_step;
  std::shared_ptr<const std::vector<std::int64_t>> qwen4_ple_tokens;
  bool has_device_attention() const noexcept {
    return gpu_attention.has_value() || static_cast<bool>(recurrent_step);
  }
  bool has_one_attention_source() const noexcept {
    return unsigned(bool(attention)) + unsigned(gpu_attention.has_value()) +
               unsigned(bool(recurrent_step)) == 1;
  }
};

// Binds one request's immutable architecture-resolved decode sequence to a
// contiguous attention-group range. The aggregate entry consumes these typed
// physical views without depending on a concrete family's prepared-unit type.
struct TransformerVulkanDecodeCohortMember {
  std::span<const TransformerVulkanDecodeLayerView> layers;
  std::span<const ServingOperation> operations;
  const ModelExecutionTensorBinding *final_output = nullptr;
  std::shared_ptr<CpuAsyncExecutionRuntime> cpu_runtime;
  CpuExecutionGroupIdentity first_attention_group;
  bool gpu_greedy_selection = false;
};

// Carries one token step's request/epoch, position, and provider-group
// associations into the constrained aggregate executor. Its borrowed spans
// remain valid for the synchronous admission call only.
class DecodeCohortTicket {
public:
  explicit DecodeCohortTicket(
      std::span<const TransformerVulkanDecodeCohortMember> members,
      bool sampling_row_only = false)
      : members_(members), sampling_row_only_(sampling_row_only) {}

  std::span<const TransformerVulkanDecodeCohortMember>
  members() const noexcept {
    return members_;
  }

  // Serving observes only the last vocabulary row; direct all-row consumers
  // keep their original tensor contract. This demand survives regrouping.
  bool sampling_row_only() const noexcept { return sampling_row_only_; }

private:
  std::span<const TransformerVulkanDecodeCohortMember> members_;
  bool sampling_row_only_;
};

// Native services provide a resolved per-shape budget on every placement
// path. The smaller direct-construction default is for internal callers.
struct TransformerVulkanGemmTuning {
  std::chrono::milliseconds budget{100};
  bool verbose = false;
  std::string save_path, load_path;
  std::shared_ptr<QuantizedVulkanTuningTable> shared_table;
};

class TransformerVulkanBackend : public CompiledDecodeProgramProvider {
public:
  // A submitted local-device export owns its request slot, transfer staging,
  // and covering completion until the host activation can be consumed.
  class PendingLocalActivationExport {
  public:
    PendingLocalActivationExport() noexcept;
    PendingLocalActivationExport(PendingLocalActivationExport &&) noexcept;
    PendingLocalActivationExport &
    operator=(PendingLocalActivationExport &&) noexcept;
    PendingLocalActivationExport(const PendingLocalActivationExport &) = delete;
    PendingLocalActivationExport &
    operator=(const PendingLocalActivationExport &) = delete;
    ~PendingLocalActivationExport();

    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }
    void complete() noexcept;

  private:
    struct Impl;
    explicit PendingLocalActivationExport(std::unique_ptr<Impl>) noexcept;
    std::unique_ptr<Impl> impl_;
    friend class TransformerVulkanBackend;
  };
  // Keeps the host source and the consumer's dedicated staging bank alive
  // after H2D submit. The following GPU pre may be queued on the same device
  // before this ticket's host completion is observed.
  class PendingLocalActivationImport {
  public:
    PendingLocalActivationImport() noexcept;
    PendingLocalActivationImport(PendingLocalActivationImport &&) noexcept;
    PendingLocalActivationImport &
    operator=(PendingLocalActivationImport &&) noexcept;
    PendingLocalActivationImport(const PendingLocalActivationImport &) = delete;
    PendingLocalActivationImport &
    operator=(const PendingLocalActivationImport &) = delete;
    ~PendingLocalActivationImport();

    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }
    void complete() noexcept;

  private:
    struct Impl;
    explicit PendingLocalActivationImport(std::unique_ptr<Impl>) noexcept;
    std::unique_ptr<Impl> impl_;
    friend class TransformerVulkanBackend;
  };
  // Read-only executable-shape check shared by direct preparation and native
  // admission before the caller's device-memory ceiling is evaluated.
  static void validate_selected_dense_backend_plan(
      const TransformerVulkanExecutionProfile &profile,
      const TransformerVulkanBackendLimits &limits,
      bool require_global_roles = true);
  // Direct dense-only construction checkpoint for a checked selected plan.
  // Ordinary native mixed-service publication remains separately gated.
  static std::shared_ptr<TransformerVulkanBackend>
  prepare_selected_dense_backend(
      std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
      TransformerVulkanBackendLimits limits, std::size_t device_index = 0,
      std::shared_ptr<VulkanRuntime> runtime = {},
      ComputationMode computation_mode = ComputationMode::Performance,
      QuantizedVulkanConvertedInputPolicy converted_input_policy =
          QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16,
      TransformerVulkanGemmTuning tuning = {});
  // A local multi-device plan may assign embedding/finalization to different
  // owners. This factory keeps every selected layer executable without
  // uploading global roles assigned to another device.
  static std::shared_ptr<TransformerVulkanBackend>
  prepare_local_selected_dense_backend(
      std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
      TransformerVulkanBackendLimits limits, std::size_t device_index,
      std::shared_ptr<VulkanRuntime> runtime,
      ComputationMode computation_mode = ComputationMode::Performance,
      QuantizedVulkanConvertedInputPolicy converted_input_policy =
          QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16,
      TransformerVulkanGemmTuning tuning = {});
  static TransformerVulkanPreparedWeightResidency prepare_immutable_weights(
      std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
      TransformerVulkanBackendLimits limits, std::size_t device_index = 0,
      std::shared_ptr<VulkanRuntime> runtime = {},
      ComputationMode computation_mode = ComputationMode::Performance);
  TransformerVulkanBackend(
      std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
      TransformerVulkanBackendLimits limits, std::size_t device_index = 0,
      std::shared_ptr<VulkanRuntime> runtime = {},
      ComputationMode computation_mode = ComputationMode::Performance,
      std::chrono::milliseconds gemm_tuning_budget =
          std::chrono::milliseconds(100),
      bool gemm_tuning_verbose = false, std::string gemm_tuning_save_path = {},
      std::string gemm_tuning_load_path = {},
      TransformerVulkanResidentAttentionTiming resident_attention_timing =
          TransformerVulkanResidentAttentionTiming::Included,
      QuantizedVulkanConvertedInputPolicy converted_input_policy =
          QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16);
  ~TransformerVulkanBackend() override;
  // Retains the registered immutable roots through one semantic plan and
  // all of its prepared readers. No registry means ordinary resident weights.
  // Empty while a registered physical root is draining or serving KV.
  std::shared_ptr<VulkanKvWeightReadLease> borrow_model_weights();
  bool has_fixed_weight_registry() const noexcept;
  const std::shared_ptr<VulkanKvFixedBufferRegistry> &
  fixed_weight_registry() const noexcept;
  // Exact registered roots of a complete set of logical layers, in registry
  // order. An empty result means the set has no independently reusable root
  // group. This observes ownership without claiming roles or choosing layers.
  std::vector<std::uint32_t> reloadable_layer_weight_buffers(
      std::span<const std::size_t> layers) const;

  // Materialize a previously CPU-only layer in already reserved
  // stable storage. The coordinator keeps the exclusive gate through the
  // separate KV and placement publication.
  struct ColdLayerWeightBacking {
    std::size_t layer;
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> ranges;
  };
  bool materialize_cold_layers(
      const QuiescentServiceGate::Exclusive &exclusive,
      VulkanKvFixedBufferRegistry &registry,
      std::span<const ColdLayerWeightBacking> layers);
  bool materialize_cold_layer(
      const QuiescentServiceGate::Exclusive &exclusive,
      VulkanKvFixedBufferRegistry &registry, std::size_t layer,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> ranges);
  bool can_materialize_cold_layer(std::size_t layer) const;
  // Pure geometry for an eligible cold layer, including generated atlas data.
  std::vector<std::size_t> cold_layer_weight_range_sizes(std::size_t layer) const;
  bool has_materialized_cold_layer(std::size_t layer) const;
  std::vector<VulkanKvFixedBufferRegistry::WorkspaceLease>
  materialized_layer_weight_ranges(std::size_t layer) const;
  void retire_materialized_cold_layers(
      const QuiescentServiceGate::Exclusive &exclusive,
      VulkanKvFixedBufferRegistry &registry, std::span<const std::size_t> layers);
  std::shared_ptr<VulkanKvMovementStaging> borrow_stopped_attention_staging(
      const QuiescentServiceGate::Exclusive &exclusive,
      QuiescentServiceGate &gate) const;
  VulkanKvBufferRoleChange try_claim_weight_reload();
  // Admission may lend one quiescent weight root to KV. A live reader leaves
  // it untouched; the ordinary planner restores absent roots before compute.
  bool try_expand_fixed_kv_capacity();
  std::shared_ptr<VulkanKvFixedBufferRegistry>
  create_fixed_kv_registry(int tokens_per_page, int pages_per_physical_layer);
  // Initializes shared KV/workspace backing from the selected heap budget.
  // This is called before service publication when no explicit pool size was
  // supplied; the fixed-role variant remains available to explicit callers.
  std::shared_ptr<VulkanKvFixedBufferRegistry>
  create_initialized_kv_registry(int tokens_per_page,
                                 std::size_t request_slots,
                                 std::size_t maximum_request_tokens);
  std::shared_ptr<VulkanKvFixedBufferRegistry> create_initialized_kv_registry(
      RequestPagedKvConfig geometry, std::size_t request_slots,
      std::size_t maximum_request_tokens,
      std::uint64_t service_selected_heap_bytes = 0,
      std::size_t exact_pages_per_physical_layer = 0,
      std::size_t bounded_workspace_bytes = 0,
      const VulkanKvCompactionScratch::Plan *selected_compaction = nullptr,
      bool anv_copy_workaround = true);
  // Additional execution bindings borrow stable ranges of this device's
  // shared KV pool. Retain the covering maintenance right until every device
  // has prepared the group and joint publication exposes the new slots.
  // Fitting additions preserve existing addresses and need no reader drain.
  VulkanKvFixedBufferRegistry::WorkspaceRequirement
  request_slot_workspace_requirement() const;
  class PreparedRequestSlotGroup {
  public:
    PreparedRequestSlotGroup(PreparedRequestSlotGroup &&other) noexcept;
    ~PreparedRequestSlotGroup();
    PreparedRequestSlotGroup(const PreparedRequestSlotGroup &) = delete;
    PreparedRequestSlotGroup &operator=(const PreparedRequestSlotGroup &) = delete;

    void publish(const QuiescentServiceGate::Exclusive &exclusive) noexcept;
    void publish(const QuiescentServiceGate::Work &work) noexcept;

  private:
    template <class MaintenanceRight>
    void publish_with(const MaintenanceRight &right) noexcept;
    friend class TransformerVulkanBackend;
    PreparedRequestSlotGroup(TransformerVulkanBackend &backend,
                             QuiescentServiceGate &gate,
                             std::size_t first_slot) noexcept
        : backend_(&backend), gate_(&gate), first_slot_(first_slot) {}
    TransformerVulkanBackend *backend_;
    QuiescentServiceGate *gate_;
    std::size_t first_slot_;
  };
  std::optional<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
  request_slot_auxiliary_workspace_requirement(std::size_t slots) const;
  std::optional<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
  request_slot_mtp_seed_requirement(std::size_t slots) const;
  std::optional<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
  parallel_input_conversion_requirement(std::size_t rows) const;
  void report_input_conversion_mode(std::size_t parallel_bytes, const char *reason);
  PreparedRequestSlotGroup prepare_request_slot_group(
      const QuiescentServiceGate::Exclusive &exclusive,
      VulkanKvFixedBufferRegistry &registry,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> workspaces,
      const VulkanKvFixedBufferRegistry::WorkspaceLease *auxiliary = nullptr,
      const VulkanKvFixedBufferRegistry::WorkspaceLease *mtp_seed = nullptr);
  PreparedRequestSlotGroup prepare_request_slot_group(
      const QuiescentServiceGate::Exclusive &exclusive,
      QuiescentServiceGate &gate, std::size_t slots);
  // Nonrelocating growth retains covering Work through private preparation,
  // joint publication or teardown. Existing addresses/readers remain valid.
  PreparedRequestSlotGroup prepare_request_slot_group(
      const QuiescentServiceGate::Work &work,
      VulkanKvFixedBufferRegistry &registry,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> workspaces,
      const VulkanKvFixedBufferRegistry::WorkspaceLease *auxiliary = nullptr,
      const VulkanKvFixedBufferRegistry::WorkspaceLease *mtp_seed = nullptr);
  PreparedRequestSlotGroup
  prepare_request_slot_group(const QuiescentServiceGate::Work &work,
                             QuiescentServiceGate &gate, std::size_t slots);
  struct RequestSlotCapacity {
    std::size_t slots;
    std::size_t workspace_bytes;
    std::size_t staging_bytes;
  };
  RequestSlotCapacity published_request_capacity() const;
  // Pins an unused tail under metadata serialization. The caller's shared
  // Work excludes destructive defrag through final backing disposal.
  // Acquire every device's
  // grant before retiring any group; unlock all grants before destroying their
  // detached backing. No service-wide pause or GPU completion wait is needed.
  class IdleRequestSlotRetirement {
  public:
    IdleRequestSlotRetirement(IdleRequestSlotRetirement &&) noexcept;
    IdleRequestSlotRetirement &operator=(IdleRequestSlotRetirement &&) noexcept;
    ~IdleRequestSlotRetirement();
    std::size_t remaining_capacity() const noexcept;
    void retire() noexcept;
    void unlock() noexcept;

  private:
    struct State;
    explicit IdleRequestSlotRetirement(std::unique_ptr<State>) noexcept;
    std::unique_ptr<State> state_;
    friend class TransformerVulkanBackend;
  };
  struct IdleRequestSlotRetirementAttempt {
    std::optional<IdleRequestSlotRetirement> grant;
    bool deferred = false;
  };
  IdleRequestSlotRetirementAttempt
  try_prepare_idle_slot_retirement(const QuiescentServiceGate::Work &work,
                                   const QuiescentServiceGate &gate,
                                   std::size_t minimum);
  bool prepare_weight_buffer_restore(
      const VulkanKvBufferRoleChange &change,
      const std::function<bool()> &cancelled = {});
  bool restore_weight_buffers(VulkanKvBufferRoleChange &change,
                              const std::function<bool()> &cancelled = {});
  // Construction-time registry adopts this backend's resident allocations.
  // The same buffers keep their weight sources and immutable tensor views.
  std::shared_ptr<VulkanKvFixedBufferRegistry>
  create_fixed_kv_registry(RequestPagedKvConfig geometry,
                           int pages_per_physical_layer,
                           const VulkanKvCompactionScratch::Plan *selected_compaction = nullptr,
                           std::uint64_t service_selected_heap_bytes = 0,
                           bool anv_copy_workaround = true);
  // Verify the complete fixed KV charge against the selected-model ceiling.
  void validate_selected_kv_registry_budget(
      const VulkanKvFixedBufferRegistry &registry,
      std::uint64_t service_selected_heap_bytes) const;
  // The backend owns the model execution charge. Service-owned attention,
  // movement and KV backings all spend the remainder of this same ceiling.
  // Startup-only device storage owned by this model outside the backend.
  void set_startup_auxiliary_device_bytes(std::uint64_t bytes);

  std::uint64_t selected_model_kv_remaining_bytes(
      std::uint64_t service_selected_heap_bytes) const;
  TransformerVulkanBackend(const TransformerVulkanBackend &) = delete;
  TransformerVulkanBackend &
  operator=(const TransformerVulkanBackend &) = delete;

  ProviderSubmissionIdentity admit_request(ModelExecutionRequestId request,
                                           std::uint64_t epoch);
  ProviderSubmissionIdentity admit_request(ModelExecutionRequestId request,
                                           std::uint64_t epoch,
                                           std::size_t workspace_rows);
  // Copy a generation's common sampling policy into its initialized slot.
  // The coordinator retains RNG/acceptance ownership; each finalization gets
  // a separate immutable preview through prepare_request_sampling_draw().
  void configure_request_sampling(ModelExecutionRequestId request,
                                  std::uint64_t epoch,
                                  const RequestSamplerState &sampler,
                                  const std::set<std::int64_t> &suppressed,
                                  std::size_t decodable_vocabulary_size = 0);
  void prepare_request_sampling_draw(ModelExecutionRequestId request,
                                      std::uint64_t epoch, int logical_begin,
                                      std::optional<std::uint64_t> raw_draw);
  // Retire idle command owners borrowing a completed prefill's old scratch.
  // Active readers remain authoritative; this operation never waits for them.
  void retire_prefill_attention_readers(
      ModelExecutionRequestId request, std::uint64_t epoch,
      std::span<const std::weak_ptr<TensorStorage>> storage) noexcept;
  void release_request(ModelExecutionRequestId request,
                       std::uint64_t epoch) noexcept;
  // A nonfinal prefill chunk has committed its layers but has no vocabulary
  // consumer. Retire its activation without admitting the next chunk or
  // releasing the request's KV reservation.
  void complete_output_free_prefill(ServingOperation finalization) noexcept;
  // A static model can lend its immutable token-embedding buffer to
  // conditioning without creating another vocabulary-sized allocation.
  TensorHandle static_token_embedding() const;
  // The assistant's planning lease covers the same immutable embedding table
  // as normal generation. Its own workspace owns the token and result rows.
  PreparedSingleGpuFloat32Dispatch prepare_assistant_embedding(
      VulkanBufferSlice tokens, std::span<const std::uint32_t> ids,
      VulkanBufferSlice output, std::size_t rows);
  void copy_qwen4_pre_head_residual(const ServingOperation &finalization,
                                    const TensorHandle &destination);
  void execute_embedding(
      ServingOperation operation, std::span<const std::int64_t> tokens,
      std::span<const DenseTransformerImageEmbedding> image_embeddings = {},
      const TensorHandle *canvas_embeddings = nullptr,
      const TensorHandle &draft_tokens = {},
      const TensorHandle *qwen4_draft_residual = nullptr);
  // Copies a known successor's token IDs into the request's disjoint charged
  // bank. The later embedding operation supplies its actual scheduler unit;
  // no future unit or KV generation is fabricated during preparation.
  bool prepare_future_embedding_tokens(ModelExecutionRequestId request,
                                       std::uint64_t epoch, int logical_begin,
                                       std::span<const std::int64_t> tokens);
  // The traversal carries the effective placement for its complete CPU
  // region. The request slot pins preallocated staging through transfer.
  // Upload seals the predecessor binding for the next GPU unit.
  void download_selected_dense_activation(
      ServingOperation first_cpu_layer,
      std::span<const FixedWeightPlace> layer_places,
      ModelExecutionTensorBinding host_output);
  // Exports the current completed embedding/layer activation for an adjacent
  // device boundary, retaining the same request-slot transfer/fence owner.
  // Serving supplies the destination tier from its published local routing
  // when it has proved an actual cross-device or CPU boundary.
  PendingLocalActivationExport submit_local_dense_activation_export(
      ServingOperation completed_source_unit,
      ModelExecutionTensorBinding host_output,
      std::optional<FixedWeightPlace> local_boundary_destination = {});
  void export_local_dense_activation(ServingOperation completed_source_unit,
                                     ModelExecutionTensorBinding host_output);
  void upload_selected_dense_activation(
      ServingOperation completed_cpu_layer,
      std::span<const FixedWeightPlace> layer_places,
      ModelExecutionTensorBinding host_input);
  // Runs the selected GPU-KV provider between CPU-selected Q/K/V projection
  // and CPU-selected output projection. The existing physical attention bank
  // owns all four device ranges until the provider and context copy settle.
  void execute_selected_cpu_dense_gpu_attention(
      TransformerVulkanBackend &attention_backend,
      ServingOperation operation, std::size_t layer,
      std::span<const FixedWeightPlace> layer_places,
      std::span<const int> positions,
      const GpuResidentTransformerAttentionPlan &attention,
      const ModelExecutionTensorBinding &query,
      const ModelExecutionTensorBinding &key,
      const ModelExecutionTensorBinding &value,
      const ModelExecutionTensorBinding &context,
      const std::optional<ModelExecutionTensorBinding> &rotary_query,
      const std::optional<ModelExecutionTensorBinding> &sinks,
      const std::shared_ptr<CpuAsyncExecutionRuntime> &cpu_runtime,
      CpuExecutionProducer &producer, CpuExecutionGroupIdentity group);
  // Imports an activation produced by a different exact local device or CPU
  // region into this backend's admitted request slot. The completed source
  // unit is the immediate predecessor of this backend's next selected layer.
  // The existing prepared transfer and predecessor-seal owners remain in use.
  void import_local_dense_activation(ServingOperation completed_source_unit,
                                     ModelExecutionTensorBinding host_input);
  PendingLocalActivationImport submit_local_activation_import(
      ServingOperation completed_source_unit,
      ModelExecutionTensorBinding host_input, bool finalization);
  // Imports the completed last-layer activation when finalization, but no
  // preceding layer, resides on this local device.
  void
  import_local_finalization_activation(ServingOperation completed_last_layer,
                                       ModelExecutionTensorBinding host_input);
  // Copies current-token GPU PLE conditioning into the prepared CPU step's
  // row-major bank before any selected CPU layer consumes it.
  void download_selected_ple_conditioning(
      ServingOperation embedding, ModelExecutionTensorBinding host_output);
  // Installs embedding-owned PLE conditioning on a different selected GPU.
  // The host bank is row-major; each layer receives its own predecessor root.
  void import_local_ple_conditioning(ServingOperation embedding,
                                     ModelExecutionTensorBinding host_input);
  // Reports whether this backend instance owns the experimental constrained
  // decode program. Callers must preserve complete-logit behavior when the
  // program is disabled or cannot admit a particular cohort.
  bool constrained_decode_enabled() const noexcept;
  // Advisory work-selection observation only: the sole active wave owns a
  // fully prepared private compiled program. Actual claims still acquire all
  // current resources and authorities; this query grants none.
  std::optional<ProviderSubmissionIdentity>
  sole_private_compiled_wave_owner() const noexcept;
  // Qualifies one selected resident GPU span for the existing cyclic retained
  // owner. An explicitly selected all-GPU external expert tail may borrow the
  // canonical ordered continuation; this does not claim a whole-token GPU
  // program for the model.
  bool cyclic_gpu_span_enabled(std::size_t first_layer, std::size_t end_layer,
                               bool gpu_external_tail = false) const;
  // Stable construction-time reason for excluding a selected GPU span.
  // nullptr means the span can use cyclic retained decode.
  const char *
  cyclic_gpu_span_unavailable_reason(std::size_t first_layer,
                                     std::size_t end_layer,
                                     bool gpu_external_tail = false) const;
  bool cyclic_gpu_external_tail_required(std::size_t layer) const;
  // A deferred CPU-attention return may lend a successor only when the
  // covering retained post owns the final activation for this layer.
  bool cyclic_gpu_post_completes_local_tail(std::size_t layer) const;
  // Reduced routed layers retain attention post but finish their expert tail
  // through the existing semantic continuation after restoring request views.
  bool cyclic_post_requires_reduced_routed_continuation(std::size_t layer) const;
  bool
  execute_decode_embedding_batch(std::span<const ServingOperation> operations,
                                 std::span<const std::int64_t> tokens,
                                 std::span<const TensorHandle> draft_tokens = {});
  void execute_ple_conditioning(ServingOperation operation,
                                std::span<const std::int64_t> tokens);
  // Collapses packed one-token PLE conditioning for a ready decode cohort
  // into shared queue submissions while retaining one exact root per
  // request/layer. Unsupported geometry remains untouched for the ordinary
  // per-request owner.
  bool
  execute_ple_conditioning_batch(std::span<const ServingOperation> operations,
                                 std::span<const std::int64_t> tokens);
  // Adopt exact prepared results per member, then submit only fresh members
  // through retained pre/post. Regrouping cannot replay a computed peer.
  std::vector<ProviderSubmissionIdentity> begin_retained_layer_batch(
      std::span<const TransformerVulkanLayerBatchMember> members);
  // A short GPU interval borrows the existing cyclic pre/post owner, including
  // member-local CPU-attention completion when its KV is on the host.
  void execute_cyclic_layer_batch(
      std::span<const TransformerVulkanLayerBatchMember> members);
  // Submit a GPU-attention cyclic layer and let the existing completion owner
  // publish its service resume after the covering fence. A selected external
  // expert tail continues through its existing ordered semantic owner.
  void begin_cyclic_gpu_layer_batch(
      std::span<const TransformerVulkanLayerBatchMember> members);
  // Submit the retained pre interval and publish each CPU result through the
  // service's deferred origin. Completion owns the later GPU post.
  // A mixed submitted/fresh group delegates only its fresh retained subset
  // when supplied. The callback owns admission or continuation of that subset;
  // adopted members remain submitted and must never be replayed.
  using FreshLayerContinuation = std::function<void(
      std::span<const TransformerVulkanLayerBatchMember>)>;
  void begin_cyclic_layer_batch(
      std::span<const TransformerVulkanLayerBatchMember> members,
      const FreshLayerContinuation &fresh_continuation = {});
  // Materialize a coordinator's new layer-zero capacity plan from fresh
  // immutable unit views. The backend records needs; it does not form cohorts.
  bool has_cyclic_layer_capacity_demand(ModelExecutionRequestId request,
                                       std::uint64_t epoch) const;
  bool grant_cyclic_layer_capacity(
      ServingOperation layer_zero, std::uint64_t cohort_serial,
      std::span<const TransformerVulkanDecodeLayerView> layers);
  // Refuse before submission when retained pre cannot acquire its resources.
  // The coordinator then reserves capacity for the unchanged fresh subset.
  // A mixed group is accepted after adopting its queued members; a supplied
  // continuation owns its fresh subset even when admission defers.
  bool try_begin_cyclic_layer_batch(
      std::span<const TransformerVulkanLayerBatchMember> members,
      const FreshLayerContinuation &fresh_continuation = {});
  // Restricted dense CPU-KV physical layer: pre and D2H complete before
  // returning, so the shared activation row can be used by another request
  // while this member's CPU attention is pending. The matching post call
  // restores exact host state to a newly claimed physical row. Float32 names
  // the CPU attention/context contract; hidden storage may be Float32,
  // Float16 or BFloat16.
  // The optional sink runs on the existing CPU-attention observer after the
  // canonical provider settles, outside the backend mutex. It receives the
  // exact host context/residual or a cancelled result with empty spans. Its
  // captured owner must retain any E07 cell until the call returns.
  using CyclicFloat32CpuCompletionSink =
      std::function<void(bool, std::span<const std::byte>,
                         std::span<const std::byte>)>;
  // Reserves existing workspace and bridge banks for one uninterrupted GPU
  // interval. Call before freezing a CPU result or initial lane entrance.
  // False means occupied banks or incompatible existing composed intervals;
  // invalid geometry and insufficient plans throw.
  // Optional failure text captures refusal state under the owner lock.
  bool try_reserve_cyclic_gpu_interval(ModelExecutionRequestId request,
                                       std::uint64_t epoch, std::size_t rows,
                                       std::size_t maximum_banks = 1,
                                       bool allow_predecessor_wait = true,
                                       std::string *failure = nullptr);
  bool try_reserve_cyclic_gpu_interval(
      std::span<const TransformerVulkanLayerBatchMember> members,
      bool allow_predecessor_wait = true,
      std::string *failure = nullptr);
  bool try_reserve_cyclic_gpu_interval(
      std::span<const TransformerVulkanCyclicRequest> members,
      bool allow_predecessor_wait = true,
      std::string *failure = nullptr);
  // The coordinator claims a ready CPU return's exact post interval before
  // handing its route to a physical worker. False retains the ready route;
  // the existing resource-release notification wakes another attempt.
  bool try_reserve_cyclic_cpu_post_interval(ModelExecutionRequestId request,
                                            std::uint64_t epoch,
                                            std::size_t rows);
  // Pin selected CPU inputs and admit the first actual CPU-return post's
  // reader/core bank. A mixed evaluated/cyclic group retires evaluated owners
  // first, without demanding another core before returning theirs. Later
  // partitions retain completion-owned preparation. False retains readiness.
  // Reserve the first cyclic post's exact reader/core. A mixed selection
  // starts with its already funded ordinary post. On refusal, report the
  // member that must await a provider resource generation before retry.
  bool try_claim_cyclic_post_resources(
      std::span<const TransformerVulkanCyclicRequest> members,
      ModelExecutionRequestId *refused = nullptr);
  // Selected cyclic layers execute members independently. Acquire one
  // complete physical bank per member atomically before pre submission.
  bool try_reserve_selected_cyclic_pre_intervals(
      std::span<const TransformerVulkanCyclicRequest> members,
      std::string *failure = nullptr);
  // This physical-unit token retains the resources selected for one layer
  // or finalization, including a bridge for an already submitted evaluation.
  // Keep this token until the selected round consumes or abandons the claim.
  class LayerResourceAdmission {
  public:
    LayerResourceAdmission(const LayerResourceAdmission &) = delete;
    LayerResourceAdmission &operator=(const LayerResourceAdmission &) = delete;
    LayerResourceAdmission(LayerResourceAdmission &&other) noexcept;
    LayerResourceAdmission &operator=(LayerResourceAdmission &&other) noexcept;
    ~LayerResourceAdmission();

  private:
    friend class TransformerVulkanBackend;
    LayerResourceAdmission(TransformerVulkanBackend *backend,
                         std::vector<ServingOperation> operations) noexcept;
    void release() noexcept;
    TransformerVulkanBackend *backend_ = nullptr;
    std::vector<ServingOperation> operations_;
  };
  // A prepared GPU evaluation still needs an indexed bridge for publishing
  // its next result. Reserve it before claiming the scheduler operation.
  // An already-submitted cyclic pre carries its own storage.
  std::optional<LayerResourceAdmission> try_reserve_evaluation_bridge(
      const ServingOperation &operation, std::span<const int> positions);
  // One bank, disjoint member rows, one grant for the exact layer group.
  std::optional<LayerResourceAdmission> try_reserve_evaluation_bridges(
      std::span<const ServingOperation> operations,
      std::span<const std::span<const int>> positions);
  std::optional<LayerResourceAdmission>
  try_reserve_cyclic_layer_admission(const ServingOperation &operation,
                                     std::size_t rows,
                                     std::uint64_t cohort_serial,
                                     bool cpu_attention);
  enum class CyclicLayerAdmissionRefusal {
    None,
    Unavailable,
    InputPending,
    CoreBusy,
    CapacityBusy
  };
  enum class CyclicAdmissionIntent { Probe, SelectedContinuation };
  // A supplied incoming source is a completed export for that member. Claim
  // capacity before import, then preserve it only for that exact producer;
  // this does not publish the new activation or wait for its H2D fence.
  std::optional<LayerResourceAdmission> try_reserve_cyclic_layer_admission(
      std::span<const ServingOperation> operations,
      std::span<const std::size_t> rows, std::uint64_t cohort_serial,
      bool cpu_attention, CyclicLayerAdmissionRefusal *refusal = nullptr,
      std::span<const std::optional<ServingOperation>> incoming_sources = {},
      CyclicAdmissionIntent intent = CyclicAdmissionIntent::Probe);
  // Called only after compiled/cyclic selection declines. Refusal has no
  // GPU effect; success carries the exact bank into retained preparation.
  std::optional<LayerResourceAdmission> try_reserve_retained_layer_core(
      std::span<const ServingOperation> operations);
  // Ready outputs with a compiled epilogue consume existing graph results.
  // Ordinary outputs need a new head submission. Keep their groups distinct.
  std::size_t compatible_finalization_prefix(
      std::span<const ServingOperation> producing) const;
  // Admit the actual logits-producing finalization subset with its existing
  // packing lane. Empty output-free subsets need no GPU resource. The common
  // admission handle returns an unconsumed lane; execution consumes it once.
  std::optional<LayerResourceAdmission> try_reserve_finalization_admission(
      std::span<const ServingOperation> operations,
      bool *capacity_refused = nullptr,
      std::span<const std::optional<ServingOperation>> incoming_sources = {});

  void record_cyclic_layer_capacity_demand(
      std::span<const ServingOperation> operations);
  // The service reserves an outbound Runnable before claiming this pending
  // predecessor. Physical work submits it, then the completion worker seals
  // it and wakes Ready admission; the coordinator never observes its fence.
  bool try_schedule_cyclic_predecessor_seal() noexcept;
  bool has_pending_decode_embedding() const noexcept;
  // A submitted ordinary predecessor still owns its slots after leaving
  // the pending batch. The coordinator must not rewind one of those jobs.
  bool can_withdraw_prefill_embedding(ModelExecutionRequestId request,
                                      std::uint64_t epoch) const;
  bool has_cyclic_gpu_interval(ModelExecutionRequestId request,
                               std::uint64_t epoch) const noexcept;
  // Immutable pre execution policy. Member-local profiles need one exact
  // resource grant per member even when their input intervals share storage.
  bool can_compose_cyclic_pre(std::size_t layer) const;
  bool has_composed_cyclic_gpu_intervals(
      std::span<const TransformerVulkanCyclicRequest> members) const noexcept;
  // Submit the already scheduled seal once, retaining its exact dispatch and
  // slot pins. Paired completion owns the scheduled claim through its wakeup,
  // even if matching compiled adoption already consumed the pending dispatch.
  TransformerVulkanLayerBatchCompletionAuthority
  submit_cyclic_predecessor_seal();
  void complete_cyclic_predecessor_seal(
      TransformerVulkanLayerBatchCompletionAuthority completion,
      bool retire_cyclic_programs = true);
  // Defer only an overlapping input producer. Before route selection,
  // preserve equal membership for possible same-command graph adoption;
  // the selected ordinary consumer no longer needs that opportunity.
  // An empty result leaves the current producer untouched.
  TransformerVulkanLayerBatchCompletionAuthority submit_layer_predecessor(
      std::span<const ServingOperation> operations,
      bool preserve_matching_cohort = false);
  void complete_layer_predecessor(
      TransformerVulkanLayerBatchCompletionAuthority completion);
  // This is a request-slot resource hint, not exclusive backend ownership.
  // Retiring it never drops an in-flight layer or its covering reader.
  void set_single_request_decode_retention(ModelExecutionRequestId request,
                                           std::uint64_t epoch,
                                           bool enabled) noexcept;
  // Only an unconsumed admission may be abandoned; physical users retain the
  // same banks through post/successors until CPU departure or final completion.
  void abandon_cyclic_gpu_interval(ModelExecutionRequestId request,
                                   std::uint64_t epoch) noexcept;
  bool try_begin_cyclic_float32_cpu_layer(
      const TransformerVulkanLayerBatchMember &member,
      CyclicFloat32CpuCompletionSink completion_sink = {});
  bool try_begin_cyclic_float32_cpu_layer(
      std::span<const TransformerVulkanLayerBatchMember> members,
      std::span<CyclicFloat32CpuCompletionSink> completion_sinks);
  // A GPU-resident attention layer keeps its exact activation bank through
  // attention and post; no host result cell or CPU bridge is involved.
  // Complete surrounding arithmetic is shared even when members bind
  // independently placed CPU and GPU attention providers.
  bool try_begin_cyclic_layer(
      std::span<const TransformerVulkanLayerBatchMember> members,
      std::span<CyclicFloat32CpuCompletionSink> completion_sinks);
  bool try_begin_cyclic_gpu_layer(
      const TransformerVulkanLayerBatchMember &member);
  bool try_begin_cyclic_gpu_layer(
      std::span<const TransformerVulkanLayerBatchMember> members);
  // Once the shared CPU observer settles the exact group, lend immutable
  // context and residual bytes to the caller's already reserved host cell.
  // The sink runs outside the backend mutex and may publish through E07.
  using CyclicFloat32CpuResultSink = void (*)(
      void *, std::span<const std::byte>, std::span<const std::byte>);
  bool visit_cyclic_float32_cpu_result(ModelExecutionRequestId request,
                                       std::uint64_t epoch, void *context,
                                       CyclicFloat32CpuResultSink sink);
  // A selected cell remains pinned by the caller while its exact context and
  // residual H2D completes. The claimed row stays held for post and E02.
  bool try_transfer_cyclic_float32_cpu_result(
      ModelExecutionRequestId request, std::uint64_t epoch,
      std::span<const std::byte> selected_context = {},
      std::span<const std::byte> selected_residual = {});
  // Completes post and the exact layer route for either selected CPU context
  // or GPU-resident attention already settled on its carried device row.
  std::optional<TransformerVulkanLayerResume> complete_cyclic_dense_layer(
      ModelExecutionRequestId request, std::uint64_t epoch,
      std::span<const std::byte> selected_context = {},
      std::span<const std::byte> selected_residual = {});
  std::vector<TransformerVulkanLayerResume> complete_cyclic_dense_layers(
      std::span<const TransformerVulkanCyclicRequest> members);
  // The selected GPU expert tail follows cyclic post but still consumes this
  // request slot. Reserve before post publishes and release after the ordered
  // expert/PLE tail, so Stop/Close cannot clear its activation mid-tail.
  void begin_cyclic_external_gpu_tail(ModelExecutionRequestId request,
                                      std::uint64_t epoch);
  void end_cyclic_external_gpu_tail(ModelExecutionRequestId request,
                                    std::uint64_t epoch) noexcept;
  // Keep the post activation alive until a cross-device export has acquired
  // its own transfer lease, even when Close forwards cancellation meanwhile.
  void begin_cyclic_activation_export(ModelExecutionRequestId request,
                                      std::uint64_t epoch);
  void end_cyclic_activation_export(ModelExecutionRequestId request,
                                    std::uint64_t epoch) noexcept;
  // A claimed deferred Vulkan round owns its post activation through result
  // publication. Cancellation records intent until this owner releases it.
  void begin_cyclic_deferred_resume(ModelExecutionRequestId request,
                                    std::uint64_t epoch);
  void end_cyclic_deferred_resume(ModelExecutionRequestId request,
                                  std::uint64_t epoch) noexcept;
  // Reduced routed storage uses the existing split-source GPU consumer after
  // attention completes; F32 experts already execute inside the layer. Ordinary
  // PLE follows the FFN; callers exclude compiled evaluation submissions.
  // The caller supplies only successfully resumed operations from one layer.
  void complete_layer_continuation(std::span<const ServingOperation> operations,
                                   std::size_t layer,
                                   TransformerSelectedCpuExpertDispatch cpu_expert = {},
                                   TransformerSelectedSharedFfnDispatch shared_ffn = {});
  // Admits a stage-major physical cohort from already resolved semantic
  // views. No member may publish the next layer until its own ordered
  // completion consumes the covering GPU submission.
  std::optional<std::vector<ProviderSubmissionIdentity>>
  try_begin_unified_physical_evaluation(const DecodeCohortTicket &ticket);
  // A local-placement boundary may retain only the consecutive layers owned
  // by this GPU. The next device begins after these member-local completions.
  std::optional<std::vector<ProviderSubmissionIdentity>>
  try_begin_unified_physical_segment(
      std::span<const TransformerVulkanLayerBatchMember> layers,
      std::size_t physical_width,
      const CpuRunnableBody &after_submit = {});
  // Submit the same selected recorded span and retain its exact execution
  // lease/publications. Returned endpoints describe frozen future coverage;
  // their activation and KV become available only after paired completion.
  std::optional<std::pair<std::vector<ServingOperation>,
                          TransformerVulkanLayerBatchCompletionAuthority>>
  try_submit_compiled_layer_segment(
      std::span<const TransformerVulkanLayerBatchMember> layers,
      std::size_t physical_width,
      const CpuRunnableBody &after_submit = {},
      std::span<const TensorHandle> activation_outputs = {});
  void complete_compiled_layer_segment(
      TransformerVulkanLayerBatchCompletionAuthority completion);
  // Accepts one aggregate request ticket and submits the architecture-approved
  // one-row decode cohort as one layer-major graph. Layer members are derived
  // inside the owner and are not constructed at the service boundary.
  std::optional<std::vector<ProviderSubmissionIdentity>>
  try_begin_decode_cohort_evaluation(const DecodeCohortTicket &ticket);
  // Replays a warmed generation from an existing semantic-layer ticket without
  // rebuilding physical bindings, descriptors or commands. The direct entry
  // below separately avoids request/layer semantic preparation and settlement.
  std::optional<std::vector<std::int64_t>>
  try_execute_compiled_decode_cohort(const DecodeCohortTicket &ticket);
  // Reuse the same retained generation with the caller's output policy.
  // Host selection reads its actual vocabulary row through existing staging;
  // token-only replay performs no full-logit readback.
  std::optional<std::vector<std::optional<std::int64_t>>>
  try_execute_compiled_decode_evaluation(const DecodeCohortTicket &ticket);
  // Orders a request-scale cohort by the retained program's slot identity and
  // tests whether that exact warmed program is ready. Sampling completion
  // order is not execution order, so the backend that owns the program also
  // owns this canonicalization.
  std::pair<RequestPagedKvStepTransaction,
            RequestPagedKvCompiledStepPublication>
  begin_compiled_decode_kv_step(const CompiledDecodeMember &member) override;
  bool prepare_direct_compiled_decode_cohort(
      std::span<CompiledDecodeMember> members,
      bool *pending_embedding = nullptr) const override;
  // Returns the live retained membership containing this subset. Services
  // can await only those peers whose callbacks can publish another decode;
  // unrelated callbacks and terminal peers must never form a global barrier.
  std::optional<CompiledDecodeCohortMembership>
  direct_compiled_decode_cohort_membership(
      std::span<const CompiledDecodeMember> members) const override;
  // Reports whether a cold cohort has established any program identity. A
  // service may use this only to avoid perturbing initial cold batch formation;
  // exact member admission remains owned by the two methods above.
  bool has_compiled_decode_program() const noexcept override;
  // Called after the common service gates fresh work. Retire every settled
  // address-bearing command/descriptor cache while retaining initialized
  // backing and request identity. A live lower owner leaves caches unchanged.
  // Fatal shutdown checks may request the exact blocking owner. Ordinary
  // maintenance probes remain silent while a legitimate reader is live.
  bool try_retire_kv_readers(
      bool diagnose_failure = false,
      std::span<const ProviderSubmissionIdentity> parked_host_returns = {}) noexcept;
  bool try_observe_unpinned_host_attention(
      const ProviderSubmissionIdentity &submission,
      const ServingOperation &operation) const noexcept;
  // Caller excludes new traversal for this exact request/epoch only. Busy
  // intersecting owners leave records unchanged; unrelated work is untouched.
  // Returns no claim on another retained semantic reader outside this backend.
  bool try_retire_request_kv_readers(ModelExecutionRequestId request,
                                     std::uint64_t epoch,
                                     bool diagnose_failure = false) noexcept;
  // Submits the request-scale path after aggregate GPU KV transactions open.
  // A null result leaves publications untouched. The returned owner retains
  // slots, command and graph through covering completion; only complete()
  // publishes candidates and returns tokens with an exact neutral receipt.
  std::unique_ptr<CompiledDecodePendingInvocation>
  try_begin_direct_compiled_decode_cohort(
      std::span<CompiledDecodeMember> members) override;
  // Consumes the already-submitted graph after its first layer completion,
  // retiring every remaining physical layer without service round trips and
  // returning one GPU-selected token per completed request.
  std::vector<std::optional<std::int64_t>>
  complete_decode_cohort_evaluation(const DecodeCohortTicket &ticket);
  // Retire the unconsumed suffix of each submitted local span after the most
  // recently completed operation. That operation may be an adopted successor.
  // Members without a cached successor return their completed operation.
  // A frozen traversal requests one common endpoint. Unequal suffix lengths
  // leave every submitted successor untouched for ordinary layer adoption.
  // Finalization and further device submissions belong to the service owner.
  std::optional<std::vector<std::optional<ServingOperation>>>
  complete_unified_physical_segment(
      std::span<const ServingOperation> completed_operations,
      bool require_common_endpoint = false);
  bool is_decode_cohort_submission(
      ProviderSubmissionIdentity submission) const noexcept;
  TransformerVulkanLayerResume resume_layer(const ProviderReadyRoute &route);
  void resume_layer_batch(std::span<const ProviderReadyRoute> routes,
                          std::span<TransformerVulkanLayerResume> dispositions,
                          std::span<const ExecutionDiagnosticDeferredHandoff>
                              handoff_diagnostics = {});
  TransformerVulkanLayerBatchCompletionAuthority
  submit_layer_batch(std::span<const ProviderReadyRoute> routes,
                     std::span<const ExecutionDiagnosticDeferredHandoff>
                         handoff_diagnostics = {});
  TransformerVulkanLayerBatchCompletionAuthority submit_layer_batch(
      std::span<const ProviderReadyRoute> routes,
      std::span<const ExecutionDiagnosticDeferredHandoff> handoff_diagnostics,
      TransformerVulkanPostAdmission admission);
  void complete_layer_batch(
      TransformerVulkanLayerBatchCompletionAuthority completion,
      std::span<TransformerVulkanLayerResume> dispositions) noexcept;
  std::size_t plan_command_recordings(std::span<const VulkanCommandRecordingCohort> cohorts);
  bool record_one_planned_command();
  SingleGpuRetainedCommandCache::Statistics command_cache_statistics() const noexcept;
  std::optional<SingleGpuRetainedCommandCache::Statistics>
  try_command_cache_statistics() const noexcept;
  ProviderInstanceIdentity provider_identity() const noexcept;
  ProviderReadinessGeneration attention_readiness_generation() const noexcept;
  std::optional<ProviderReadyRoute> claim_attention_ready_route() noexcept;
  // A wavefront request can carry two chunks sharing one provider slot.
  // Resolve a claimed route through its retained completion job/unit identity.
  bool attention_ready_operation_matches(
      const ProviderReadyRoute &route, const ServingOperation &operation) const noexcept;
  bool cancel_layer(ModelExecutionRequestId request,
                    std::uint64_t epoch) noexcept;
  void execute_ple(ServingOperation operation, std::size_t layer);
  void execute_routed_moe(ServingOperation operation, std::size_t layer);
  void execute_routed_moe_batch(std::span<const ServingOperation> operations,
                                std::size_t layer,
                                TransformerSelectedCpuExpertDispatch cpu_expert = {},
                                TransformerSelectedSharedFfnDispatch shared_ffn = {});
  void execute_remote_shared_ffn(
      const TransformerVulkanSharedFfnBatchMember &member,
      std::size_t layer);
  void download_packed_routed_input(
      ServingOperation operation, std::size_t layer,
      ModelExecutionTensorBinding host_normalized_input);
  bool execute_packed_expert_projection(
      ServingOperation operation, std::size_t layer, std::size_t expert,
      bool down_projection, std::size_t row_begin, std::size_t row_count,
      ModelExecutionTensorBinding host_input,
      ModelExecutionTensorBinding host_bias,
      ModelExecutionTensorBinding host_output);
  void execute_packed_expert_projection_batch(
      std::span<const TransformerVulkanPackedExpertBatchMember> members,
      std::size_t layer, std::size_t expert, bool down_projection);
  void execute_packed_expert_projection_batch(
      std::span<const TransformerVulkanPackedExpertBatchMember> members,
      std::size_t layer, std::size_t expert,
      VulkanExpertProjection projection);
  // The packed expert owner retains one immutable host zero-bias bank for
  // projections whose model weight has no declared bias.
  ModelExecutionTensorBinding packed_expert_zero_bias(std::size_t width) const;
  void
  upload_packed_routed_output(ServingOperation operation, std::size_t layer,
                              ModelExecutionTensorBinding host_routed_output);
  // Uploads the frozen independent cohort through one exact covering fence.
  void upload_packed_routed_output_batch(
      std::span<const TransformerVulkanPackedOutputBatchMember> members,
      std::size_t layer);
  void execute_dense_and_routed_moe(ServingOperation operation,
                                    std::size_t layer);
  void execute_dense_and_routed_moe_batch(
      std::span<const ServingOperation> operations, std::size_t layer);
  void bind_attention_readiness_signal(
      ProviderProgressNotifier progress_notifier) noexcept;
  // Releases the optional CPU-runtime recording source after all service
  // workers have joined and before that shared runtime begins shutdown.
  void release_runnable_sources() noexcept;
  // Delegate one actual CPU-attention group hold to the existing CPU runtime;
  // the shared completion observer and other groups remain runnable.
  void test_only_hold_next_cpu_attention(bool hold);
  bool test_only_wait_cpu_attention_runnable_blocked();
  void test_only_hold_next_attention_settlement(bool hold);
  bool test_only_wait_attention_settlement_blocked();
  void test_only_hold_after_next_attention_settlement(bool hold);
  bool test_only_wait_after_attention_settlement_blocked();
  // Pauses a covered pre/attention/post invocation after queue submission but
  // before its covering fence is settled by the host.
  void test_only_hold_covered_cyclic_completion(
      bool hold, bool multi_member_only = false);
  bool test_only_wait_covered_cyclic_completion_blocked();
  void test_only_hold_cyclic_predecessor_seal(bool hold);
  bool test_only_wait_cyclic_predecessor_seal_blocked();
  void test_only_hold_selected_cpu_post_join(bool hold);
  bool test_only_wait_selected_cpu_post_join_held();
  bool test_only_wait_selected_cpu_post_join_contended();
  void test_only_hold_selected_cpu_post_reader_claim(bool hold);
  bool test_only_wait_selected_cpu_post_reader_claim_held();
  // Borrow the actual selected CPU-return interval after its capacity claim
  // but before its reader claim, to test exact owner-release wakeup.
  std::shared_ptr<void> test_only_pin_cyclic_cpu_post_interval(
      ModelExecutionRequestId request, std::uint64_t epoch);
  // Wake an exact selected compact CPU-result join without touching a carried
  // interval that an in-flight physical claim has not entered yet.
  bool cancel_selected_cpu_post_join(ModelExecutionRequestId request,
                                     std::uint64_t epoch) noexcept;
  // Retain an independent physical workspace reader for deterministic cohort
  // admission contention; the returned owner must die before this backend.
  std::shared_ptr<void>
  test_only_borrow_decode_workspace_bank(std::size_t bank);
  // Observe a held CPU-attention owner's general pre workspace after D2H.
  std::size_t test_only_cpu_pre_workspace_slots(
      ModelExecutionRequestId request, std::uint64_t epoch) const;
  std::size_t test_only_leased_decode_workspace_slots() const noexcept;
  // Read-only values from the private owner, with no retained execution lease.
  struct PackedExecutionBackingObservation {
    std::uint64_t physical_bytes, selected_heap_bytes, planned_selected_heap_bytes;
    std::size_t physical_allocations;
  };
  // Observe the initialized private GEMM owner independently of unrelated
  // resident model buffers. This neither acquires nor resizes its capacity.
  PackedExecutionBackingObservation test_only_packed_execution_backing() const;
  // Read existing holder identities without acquiring capacity or waiting for
  // the metadata lock. A busy lock is reported explicitly, not as empty state.
  std::string resource_owner_diagnostics() const;
  // Diagnostic-only classification of the exact submitted operation. A busy
  // metadata lock or another prefill chunk returns an unspecified completion;
  // this never polls a fence, waits for execution or grants readiness.
  const char *completion_wait_reason(const ServingOperation &operation) const noexcept;
  // Observe only the slot and operation named by the retained origin. Host
  // pending means that no observed pre/return interval is still attached.
  const char *deferred_attention_placement_phase(
      const ProviderSubmissionIdentity &submission,
      const ServingOperation &operation) const noexcept;
  std::string test_only_resource_owner_diagnostics() const {
    return resource_owner_diagnostics();
  }
  std::size_t test_only_peak_decode_workspace_slots() const noexcept;
  // Observes the exact charged shared-core lease inventory before the
  // pipelined selector is enabled; the owner is returned only to tests.
  std::pair<std::size_t, std::shared_ptr<void>>
  test_only_borrow_shared_core_bank();
  struct CyclicCompletionInventory {
    std::size_t capacity = 0;
    std::size_t live_publications = 0;
    std::size_t active_callbacks = 0;
  };
  // Observe while the test owns a held completion, before source shutdown.
  CyclicCompletionInventory test_only_cyclic_completion_inventory() const;
  std::shared_ptr<void> test_only_borrow_cyclic_completion_publication();
  std::shared_ptr<void> test_only_borrow_attention_bridge_program(
      std::size_t layer, std::size_t rows);
  std::size_t test_only_live_cyclic_gpu_intervals(
      std::optional<ModelExecutionRequestId> request = {},
      std::optional<std::size_t> rows = {}) const;
  // A submitted future pre or retained evaluation already owns this layer's
  // KV grants. The coordinator adopts the exact operation without re-execution.
  // A nonblocking probe only reports positive observations. A busy backend
  // cannot certify that there is no preparation for the operation.
  bool has_submitted_layer_preparation(
      const ServingOperation &operation, bool nonblocking_probe = false) const;
  // Observe a prepared successor binding while its post completion still
  // withholds the semantic route and the request's completed predecessor.
  bool test_only_has_queued_cyclic_post_successor(
      ModelExecutionRequestId request, std::uint64_t epoch) const;
  bool test_only_has_submitted_cyclic_preparation(
      ModelExecutionRequestId request, std::uint64_t epoch) const;
  // Wait on the exact private phase's physical retirement, without adopting it.
  bool test_only_wait_cyclic_pre_physical_retirement(
      ModelExecutionRequestId request, std::uint64_t epoch) const;
  bool test_only_cyclic_post_input_reader_available(
      ModelExecutionRequestId request, std::uint64_t epoch) const;
  void test_only_wait_attention_submissions(std::uint64_t count);
  void test_only_hold_attention_ready_notifications(bool hold);
  void test_only_wait_attention_settlements(std::uint64_t count);
  void test_only_wait_attention_publications(std::uint64_t generation);
  // Observes a published route while the observer deliberately retains the
  // backend mutex, allowing direct claim-path synchronization evidence.
  void
  test_only_set_ready_backend_lock_hook(void *context,
                                        void (*hook)(void *) noexcept) noexcept;
  // Observe a request-local non-layer GPU claim after metadata unlock.
  void test_only_set_after_slot_reservation_hook(
      void *context,
      void (*hook)(void *, const ServingOperation &) noexcept) noexcept;
  // Hold semantic post publication after its GPU/core consumers have settled,
  // without holding the backend lock or blocking independent ready members.
  void test_only_set_before_cyclic_post_publication_hook(
      void *context,
      void (*hook)(void *, const ServingOperation &) noexcept) noexcept;
  // Expose the existing unlock opportunity between independent origins.
  void test_only_set_after_cyclic_adoption_group_hook(
      void *context, void (*hook)(void *) noexcept) noexcept;
  void test_only_set_before_cyclic_pre_retirement_hook(
      void *context,
      void (*hook)(void *, const ServingOperation &) noexcept) noexcept;
  std::size_t test_only_ready_route_count() const noexcept;
  std::uintptr_t test_only_evaluation_command_owner(
      ModelExecutionRequestId request, std::uint64_t epoch) const;
  TensorHandle test_only_prefill_compiled_parameter_view(
      std::size_t request_slot, std::size_t layer = 0) const;
  std::vector<TransformerVulkanPostAttentionScratchRange>
  test_only_live_post_attention_scratch_ranges() const;
  void test_only_hold_prepared_waves_before_submission(bool hold);
  bool test_only_wait_prepared_waves_before_submission(std::size_t count);
  // Holds complete pre-attention GPU phases before their submitted-WAVE slots
  // retire, so tests do not mistake an intermediate queue fence for a WAVE.
  void test_only_hold_pre_attention_wave_retirements(bool hold);
  void test_only_wait_pre_attention_wave_retirements(std::size_t count);
  void test_only_release_one_pre_attention_wave_retirement();
  bool test_only_probe_attention_producer_retention();
  void test_only_wait_submitted_wave_admissions(std::uint64_t count);
  void test_only_wait_submitted_wave_window_waits(std::uint64_t count);
  // Hold a hot whole-token command after queue submission, while its exact
  // graph/fence owner remains live and before the host observes completion.
  void test_only_hold_compiled_decode_after_submit(bool hold);
  bool test_only_wait_compiled_decode_after_submit();
  bool test_only_wait_compiled_decode_after_submit_count(std::size_t count);
  void test_only_hold_retained_prefill_after_submit(bool hold);
  bool test_only_wait_retained_prefill_after_submit(std::size_t count = 1);
  // Holds finalization cohorts immediately before canonical selector admission.
  void test_only_hold_finalization_selection(bool hold);
  // Waits until the requested finalization cohorts reach the test-only hold.
  void test_only_wait_finalization_selection(std::size_t count);
  void test_only_hold_selected_finalization_batches(bool hold);
  void test_only_wait_selected_finalization_batches(std::size_t count);
  bool test_only_layer_execution_active(ModelExecutionRequestId request,
                                        std::uint64_t epoch) const noexcept;
  bool test_only_cyclic_export_cancel_deferred(
      ModelExecutionRequestId request, std::uint64_t epoch) const noexcept;
  struct CompiledLogitSnapshot {
    ModelExecutionRequestId request;
    std::vector<float> logits;
    bool retained_program = true;
    std::int64_t last_position = -1;
  };
  // Captures completed device logits only for numerical differential tests.
  // Configure before request submission; ordinary decode performs no readback.
  void test_only_enable_compiled_logit_capture();
  bool test_only_compiled_logit_capture_enabled() const;
  std::vector<CompiledLogitSnapshot> test_only_compiled_logits() const;
  void test_only_enable_packed_layer_checkpoint(std::size_t layer = 0);
  std::vector<float> test_only_packed_layer_checkpoint() const;
  struct LayerTensorSnapshot {
    ModelExecutionRequestId request;
    std::uint64_t epoch;
    std::size_t layer;
    std::int64_t token_begin;
    std::string role;
    std::vector<float> values;
  };
  // Numerical diagnosis on actual recurrent cores and routed tails, disabled in
  // serving. Each completed member gets its own readback; shared host scratch
  // would race between independently executing routed cohorts.
  void test_only_enable_layer_tensor_capture();
  std::vector<LayerTensorSnapshot> test_only_layer_tensors() const;
  void test_only_enable_attention_input_capture(std::size_t layer,
                                                int position);
  std::pair<std::vector<float>, std::vector<float>>
  test_only_attention_inputs() const;
  // Returns the captured post-normalization value row for oracle diagnosis.
  std::vector<float> test_only_attention_values() const;
  void test_only_hold_next_packed_expert_submission(bool hold);
  ModelExecutionRequestId test_only_wait_packed_expert_submission_blocked();
  void test_only_wait_packed_expert_submissions(std::uint64_t count);
  void test_only_hold_next_expert_batch_after_admission(bool hold);
  bool test_only_wait_expert_batch_after_admission();
  void test_only_hold_next_selected_cpu_expert(bool hold);
  bool test_only_wait_selected_cpu_expert();
  bool test_only_wait_selected_cpu_expert_completion();
  bool test_only_wait_selected_gpu_expert_completion();
  bool
  test_only_wait_expert_batch_admissions(std::uint64_t count,
                                         std::chrono::milliseconds timeout);
  bool test_only_first_two_expert_batch_device_ranges_disjoint() const;
  bool test_only_has_resident_weight(std::string_view role) const;
  void execute_finalization(ServingOperation operation,
                            ModelExecutionTensorBinding output);
  // Uses the existing retained finalization lane and completion authority,
  // exporting normalized activations without LM projection or sampling.
  void execute_hidden_state_finalization_batch(
      std::span<const ServingOperation> operations,
      std::span<const ModelExecutionTensorBinding> outputs,
      TransformerVulkanLayerBatchCompletionAuthority *completion = nullptr);
  void execute_finalization_batch(
      std::span<const ServingOperation> operations,
      std::span<const ModelExecutionTensorBinding> outputs);
  // Service sampling consumes only the final row of each prefill/decode
  // member. Shared physical execution explicitly preserves full-row demand
  // for complete-tensor callers; direct backend callers may also use the API above.
  std::vector<std::optional<std::int64_t>> execute_sampling_finalization_batch(
      std::span<const ServingOperation> operations,
      std::span<const ModelExecutionTensorBinding> outputs,
      bool greedy_selection,
      TransformerVulkanLayerBatchCompletionAuthority *completion = nullptr,
      bool sampling_row_only = true);
  // Each1 entry selects a small GPU token result; a0 entry keeps
  // only that member's host logit consumer. Async completion owns this choice.
  std::vector<std::optional<std::int64_t>> execute_sampling_finalization_batch(
      std::span<const ServingOperation> operations,
      std::span<const ModelExecutionTensorBinding> outputs,
      std::span<const std::uint8_t> device_selection,
      TransformerVulkanLayerBatchCompletionAuthority *completion = nullptr,
      std::span<const std::uint8_t> sampling_rows_only = {},
      std::span<const TensorHandle> normalized_outputs = {},
      std::span<const TensorHandle> draft_outputs = {},
      std::size_t draft_vocabulary = 0,
      std::span<const TensorHandle> draft_inputs = {},
      std::span<const TensorHandle> draft_feedback = {},
      std::span<const std::vector<std::uint64_t>> draft_draws = {});
  // Retire the exact deferred retained head and publish its CPU-visible result.
  std::vector<std::optional<std::int64_t>> complete_finalization_batch(
      TransformerVulkanLayerBatchCompletionAuthority completion);
  // The constrained decode program selects greedy tokens on-device only when
  // its service caller has proved that no complete-logit consumer exists.
  std::vector<std::int64_t> execute_greedy_finalization_batch(
      std::span<const ServingOperation> operations,
      std::span<const ModelExecutionTensorBinding> outputs);

  // Memory/status callers can omit the cache inventory traversal.
  TransformerVulkanBackendSnapshot
  snapshot(bool include_cache_inventory = true) const noexcept;
  std::optional<TransformerVulkanResourceObservation>
  try_resource_observation() const noexcept;
  const TransformerVulkanBackendLimits &limits() const noexcept;
  // Immutable startup selection; source planning does not inspect cache state.
  bool uses_secondary_phase_commands() const noexcept;
  ComputationMode computation_mode() const noexcept;
  const std::shared_ptr<const TransformerVulkanExecutionProfile> &
  profile() const noexcept;
  // Empty for the established whole-GPU backend. Selected dense placement is
  // immutable after construction and remains owned by this backend.
  std::span<const FixedWeightPlace> selected_dense_layer_places() const noexcept;
  // Source-plan-checked routed provider choices. Empty for a non-routed
  // layer. During serving, borrow under the service's execution right:
  // a stopped whole-layer publication may change a cold layer's choices.
  std::span<const FixedWeightPlace>
  selected_expert_places(std::size_t layer) const;
  // Returns only allocations retained by this backend construction owner;
  // unrelated services on the same physical heap remain transient pressure.
  const VulkanRequestHeapCapacityBaseline &
  request_heap_capacity_baseline() const noexcept;
  // Projects the exact lazy request arena and transfer staging allocations.
  std::array<VulkanBufferAllocationRequirement, 2>
  request_allocation_requirements(std::size_t workspace_rows) const;
  // Exposes only the selected runtime identity for request-local GPU KV
  // reservation; the backend retains execution and queue ownership.
  const std::shared_ptr<VulkanRuntime> &selected_runtime() const noexcept;
  TensorHandle mtp_seed_output(const ServingOperation &operation,
                               std::size_t rows) const;
  TensorHandle mtp_verification_input(ModelExecutionRequestId request,
                                      std::uint64_t epoch, std::size_t rows) const;
  TensorHandle mtp_token_feedback_output(const ServingOperation &operation,
                                         std::size_t rows) const;
  // Resolves service exact-M tuning before request admission. No descriptor
  // resources are installed; the backend retains all execution buffers.
  void prepare_service_packed_tuning();
  void initialize_service_execution(
      std::shared_ptr<VulkanInitializedBufferPool> transfer_arena = {},
      std::size_t movement_window_bytes = 0, std::size_t host_share = 0);
  // Close drains readers before retiring recorded service computations.
  void release_service_execution() noexcept;
  // Frozen once from the selected runtime; snapshots do not reprobe model
  // upload buffer shapes on every observation.
  TransformerVulkanDeviceMemoryRequirement
  selected_device_memory_requirement() const noexcept;
  // Resolve both widths for this GPU's existing resident assignment before
  // request admission. The layouts own no new Vulkan storage.
  void prepare_prefill_workspace_modes(
      std::size_t minimum_prefill_rows = TransformerPrefillWorkspaceShape::minimum_row_limit,
      std::size_t maximum_prefill_rows = 0,
      std::optional<TransformerPrefillWorkspaceShape> upper_shape = {});
  std::size_t minimum_request_slot_workspace_rows() const noexcept;
  const TransformerVulkanPrefillWorkspaceModes *
  prefill_workspace_modes() const noexcept;
  // Aligned slot-local, auxiliary and staging bytes needed for recovery.
  std::optional<std::uint64_t> try_prefill_workspace_recovery_bytes(
      std::size_t target_rows, bool final_plan = false) const;

  class PreparedSharedWorkspaceRebind {
  public:
    ~PreparedSharedWorkspaceRebind();
    std::span<const VulkanInitializedBufferPool::RetainedBackingSpec>
    service_workspaces() const noexcept;
    VulkanInitializedBufferPool::HostClaims &host_claims() noexcept;
    void publish(
        const QuiescentServiceGate::Exclusive &exclusive,
        std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> compacted = {});

  private:
    friend class TransformerVulkanBackend;
    struct State;
    explicit PreparedSharedWorkspaceRebind(std::unique_ptr<State> state);
    void install(const QuiescentServiceGate::Exclusive *exclusive,
                 const QuiescentServiceGate::Work *local,
                 std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> compacted);
    std::unique_ptr<State> state_;
  };
  // Check the compatible serving ranges in acquisition order without
  // publishing leases or closing any new entrances.
  std::vector<std::size_t> slot_host_shortfall(
      std::size_t count, std::size_t movement_bytes,
      std::size_t status_bytes, std::size_t mtp_bytes) const;
  bool slot_arenas_fit(std::size_t count, std::size_t movement_bytes,
                       std::size_t status_bytes,
                       VulkanInitializedBufferPool::HostClaims *host_claims = nullptr) const;
  struct SharedWorkspaceSlotGrowth {
    std::size_t count;
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> service_workspaces;
    std::size_t movement_bytes = 0;
    std::size_t status_bytes = 0;
  };
  class SharedWorkspaceRebindPlan {
  public:
    ~SharedWorkspaceRebindPlan();
    std::uint64_t mapped_replacement_heap_bytes() const noexcept;
    bool fund_host_growth();
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
    requirements() const noexcept;
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
    stable_requirements() const noexcept;
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
    attention_requirements() const noexcept;

  private:
    friend class TransformerVulkanBackend;
    struct State;
    explicit SharedWorkspaceRebindPlan(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
  };
  std::unique_ptr<SharedWorkspaceRebindPlan> describe_shared_workspace_rebind(
      VulkanKvFixedBufferRegistry &registry,
      const TransformerVulkanPrefillWorkspaceModes::Layout &target,
      std::size_t attention_workspace_bytes = 0,
      std::optional<SharedWorkspaceSlotGrowth> growth = {},
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> next_attention = {},
      bool allow_host_growth = false);
  bool try_reserve_shared_workspace_rebind(
      const QuiescentServiceGate::Work &work,
      SharedWorkspaceRebindPlan &plan);
  // The coordinator has drained every authorized chunk through all layers.
  // Prepare every selected device before publishing any replacement. The
  // existing backing remains usable if a device refuses its preparation.
  // Added slot backing is replaced with the shared layout under the same drain.
  std::unique_ptr<PreparedSharedWorkspaceRebind>
  prepare_shared_workspace_rebind(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::unique_ptr<SharedWorkspaceRebindPlan> plan,
      std::vector<std::shared_ptr<TensorStorage>> compaction_backing = {},
      std::span<VulkanKvFixedBufferRegistry::WorkspaceLease> attention_grants = {});

  // Caller excludes future submissions on this device and proves the last
  // activation handoff. A busy provider leaves the funded plan untouched.
  bool try_publish_local_workspace(
      const QuiescentServiceGate::Work &work,
      std::unique_ptr<SharedWorkspaceRebindPlan> &plan,
      std::span<VulkanKvFixedBufferRegistry::WorkspaceLease> attention = {},
      bool diagnose_failure = false);

private:
  std::unique_ptr<PreparedSharedWorkspaceRebind> prepare_workspace_installation(
      const QuiescentServiceGate::Exclusive *exclusive,
      const QuiescentServiceGate::Work *local,
      std::unique_ptr<SharedWorkspaceRebindPlan> plan,
      std::vector<std::shared_ptr<TensorStorage>> compaction_backing,
      std::span<VulkanKvFixedBufferRegistry::WorkspaceLease> attention_grants);
  std::shared_ptr<VulkanKvFixedBufferRegistry> create_weight_registered_kv_pool(
      RequestPagedKvConfig geometry, int pages_per_physical_layer,
      std::shared_ptr<VulkanKvCompactionScratch> scratch,
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &available,
      VulkanKvFixedBufferRegistry::KvBackingLayout backing_layout =
          VulkanKvFixedBufferRegistry::KvBackingLayout::SeparateStreams,
      std::span<const std::shared_ptr<TensorStorage>> workspace_roots = {},
      bool anv_copy_workaround = true);

  // Reservation and start may share one metadata-lock interval. This is the
  // same execution body used by the public direct-start entry point. Optional
  // core-capacity output describes this attempt, not a later pool snapshot.
  bool try_begin_cyclic_layer_locked(
      std::span<const TransformerVulkanLayerBatchMember> members,
      std::span<CyclicFloat32CpuCompletionSink> completion_sinks,
      std::unique_lock<std::mutex> &lock, const char **refusal = nullptr,
      bool *core_bank_unavailable = nullptr);
  void publish_cyclic_deferred_members(
      std::span<const TransformerVulkanLayerBatchMember> members);
  void run_cyclic_layer_batch(
      std::span<const TransformerVulkanLayerBatchMember> members,
      bool defer_service_resume);
  // Retain the original result indices. Unsubmitted cyclic service
  // partitions are returned to the coordinator before taking a new bank.
  TransformerVulkanLayerBatchCompletionAuthority submit_layer_partitions(
      std::span<const ProviderReadyRoute> routes,
      std::vector<std::vector<std::size_t>> partitions,
      std::span<const ExecutionDiagnosticDeferredHandoff> diagnostics,
      TransformerVulkanPostAdmission admission, bool later_cyclic_posts);
  TransformerVulkanLayerBatchCompletionAuthority
  submit_cyclic_layer_post_routes(std::span<const ProviderReadyRoute> routes,
                                  TransformerVulkanPostAdmission admission);
  class Impl;
  void retire_superseded_future_embedding_tokens(const ServingOperation &);
  void submit_reserved_future_embedding_tokens(
      ModelExecutionRequestId request, std::uint64_t epoch,
      int logical_begin, std::vector<std::uint32_t> ids);
  explicit TransformerVulkanBackend(std::unique_ptr<Impl> prepared);
  friend class TransformerVulkanLayerBatchCompletionAuthority;
  friend class TransformerVulkanBackendTestAccess;
  // Lets the existing compiled test companion inject a smaller physical
  // capacity view without allocating an artificial multi-gigabyte buffer.
  void test_only_replace_request_heap_capacity_baseline(
      VulkanRequestHeapCapacityBaseline baseline);
  // The host bridge remains necessary for reduced representations. A private
  // companion can exercise it with Float32 for transfer-only differential
  // tests.
  enum class PackedExpertIntermediateDomain {
    SelectedDevice,
    Float32HostBridge
  };
  // The tester borrows only settled phase bindings; ordinary execution has
  // no observer and performs no diagnostic readback or callback allocation.
  using PackedExpertPhaseObserver = std::function<void(
      std::size_t, bool, bool,
      std::span<const TransformerVulkanPackedExpertBatchMember>)>;
  // Executes one typed final-output cohort under either the measured single-owner
  // policy or the independently configured parallel-lane policy.
  std::vector<std::optional<std::int64_t>> execute_finalization_group(
      std::span<const ServingOperation> operations,
      std::span<const ModelExecutionTensorBinding> outputs,
      std::span<const std::uint8_t> device_selection = {},
      std::span<const std::uint8_t> sampling_rows_only = {},
      TransformerVulkanLayerBatchCompletionAuthority *completion = nullptr,
      DenseTransformerOutputDemand output_demand = DenseTransformerOutputDemand::FullLogits,
      std::span<const TensorHandle> normalized_outputs = {},
      std::span<const TensorHandle> draft_outputs = {},
      std::size_t draft_vocabulary = 0,
      std::span<const TensorHandle> draft_inputs = {},
      std::span<const TensorHandle> draft_feedback = {},
      std::span<const std::vector<std::uint64_t>> draft_draws = {});
  // Executes the packed-expert continuation while retaining the common
  // routing, activation, merge, and hybrid-tail owners. Only the test companion
  // freezes eligible candidates to isolate residence from timing-driven
  // choices.
  void execute_packed_dense_and_routed_moe_batch(
      std::span<const ServingOperation> operations, std::size_t layer,
      PackedExpertIntermediateDomain intermediate_domain =
          PackedExpertIntermediateDomain::SelectedDevice,
      const PackedExpertPhaseObserver &test_observer = {},
      bool deterministic_candidates = false,
      TransformerSelectedSharedFfnDispatch shared_ffn = {});
  // Reuses an already-claimed routed cohort bank when the packed projection
  // is one phase of that same cohort; no index claims an independent bank.
  void execute_packed_expert_projection_batch_with_scratch(
      std::span<const TransformerVulkanPackedExpertBatchMember> members,
      std::size_t layer, std::size_t expert,
      VulkanExpertProjection projection,
      std::optional<std::size_t> routed_cohort_scratch,
      bool resident_hybrid = false, bool deterministic_candidates = false);
  // Prepare the same CPU-return operands for either immediate direct use or
  // adoption by the service's existing retained post. Only the latter defers
  // copy submission/completion; the public direct transfer keeps its contract.
  bool prepare_cyclic_cpu_return(
      ModelExecutionRequestId request, std::uint64_t epoch,
      std::span<const std::byte> selected_context,
      std::span<const std::byte> selected_residual, bool defer_to_post);
  // The singleton GPIP span and physical-M successor share one owner for
  // prepared roots, provider grants, command lifetime, and logical release.
  std::optional<std::vector<ProviderSubmissionIdentity>>
  try_begin_retained_physical_evaluation(
      std::span<const TransformerVulkanLayerBatchMember> layers,
      std::size_t physical_width, bool explicit_local_span = false,
      const CpuRunnableBody &after_submit = {});
  std::optional<std::vector<ProviderSubmissionIdentity>>
  compile_decode_cohort_evaluation(
      const DecodeCohortTicket &ticket,
      std::vector<std::optional<std::int64_t>> *completed_cpu,
      std::span<const TransformerVulkanLayerBatchMember> local_layers = {},
      std::size_t local_width = 0,
      const CpuRunnableBody &after_submit = {});
  void release_layer_admission(
      std::span<const ServingOperation> operations) noexcept;
  PreparedRequestSlotGroup prepare_request_slot_group(
      VulkanKvFixedBufferRegistry &registry,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceLease> workspaces,
      const VulkanKvFixedBufferRegistry::WorkspaceLease *auxiliary,
      const VulkanKvFixedBufferRegistry::WorkspaceLease *mtp_seed);
  PreparedRequestSlotGroup
  prepare_request_slot_group(QuiescentServiceGate &gate, std::size_t slots);
  PreparedRequestSlotGroup prepare_request_slot_group(
      QuiescentServiceGate &gate,
      std::shared_ptr<VulkanInitializedBufferPool> workspace, std::size_t slots,
      std::shared_ptr<TensorStorage> auxiliary = {},
      std::shared_ptr<TensorStorage> mtp_seed = {});
  std::shared_ptr<Impl> impl_;
};

} // namespace vulformer

#endif
