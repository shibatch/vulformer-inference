#pragma once

#include "execution/protocol/transformer_output_demand.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace vulformer {

class DenseTransformerExecutionModel;
class TransformerPackedExpertAuthority;
class RequestPagedKvState;
class CpuRoutedWorkspacePlan;
struct CpuPhysicalBatcherConfig;
struct TransformerExecutionConfig;
struct RequestPagedKvConfig;
struct CpuTransformerGemmPolicy;
enum class ActivationStorageMode : std::uint8_t;

// Resolve physical page widths and semantic aliases from every selected layer.
// This resource prototype owns no request: the service binds its real request
// ID and page size before the canonical reservation validates and adopts it.
// Zero selected paged layers produce an empty inventory, never a dummy pool;
// that model executes with its recurrent state instead of a KV reservation.
RequestPagedKvConfig plan_dense_transformer_paged_kv_geometry(
    const TransformerExecutionConfig &config);

// One common projection resolves CPU physical bank geometry for execution and
// native capacity queries. Caller row/member/N-job ceilings remain explicit.
CpuPhysicalBatcherConfig plan_dense_transformer_cpu_physical_batcher(
    const TransformerExecutionConfig &config, std::size_t max_members,
    std::size_t max_rows, std::size_t max_n_jobs,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits);

// Source-only queries account for actual retained expert projection extents
// without materializing ordinary scalar weight adapters.
CpuPhysicalBatcherConfig plan_dense_transformer_cpu_physical_batcher(
    const TransformerExecutionConfig &config, std::size_t max_members,
    std::size_t max_rows, std::size_t max_n_jobs,
    const TransformerPackedExpertAuthority *experts,
    CpuTransformerGemmPolicy policy,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits);

// Selected CPU arithmetic adds only the scratch required by actual projection
// consumers. Ordinary capacity callers retain the floating config overload.
CpuPhysicalBatcherConfig plan_dense_transformer_cpu_physical_batcher(
    const DenseTransformerExecutionModel &model, std::size_t max_members,
    std::size_t max_rows, std::size_t max_n_jobs,
    CpuTransformerGemmPolicy policy,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits);

// Projects the CPU routed step into one resource inventory. E02 advances its
// layers only after physical settlement; no expert intermediate crosses the
// residual boundary. Allocation, admission and observation count this once.
CpuRoutedWorkspacePlan plan_dense_transformer_cpu_routed_workspace(
    const TransformerExecutionConfig &config, std::size_t rows,
    ActivationStorageMode storage);

// The CPU attention conversion owner resolves each actual layer's widths.
// Native query and admitted step planning consume this same inventory.
std::size_t dense_transformer_conversion_scratch_float_elements(
    const TransformerExecutionConfig &config, std::size_t rows,
    ActivationStorageMode storage);

// Independent CPU caller ceilings keep final-logit/conversion, selected-row
// metadata and expert arena demand separate. The same quantities compose one
// staged batch and active peer demand; they own no admission or lifecycle.
struct DenseTransformerCpuRoutedCapacity {
  std::size_t provisional_float_capacity = 0;
  std::size_t routed_rows = 0;
  std::size_t workspace_float_capacity = 0;

  std::optional<DenseTransformerCpuRoutedCapacity>
  try_add(const DenseTransformerCpuRoutedCapacity &other) const noexcept;
  bool fits(const DenseTransformerCpuRoutedCapacity &limits) const noexcept;
};

struct DenseTransformerPhysicalRequirements {
  std::size_t provisional_float_capacity = 0;
  std::size_t maximum_gemm_roots = 0;
  std::size_t maximum_attention_roots = 0;
  std::size_t external_root_capacity = 0;
  std::size_t continuation_capacity = 0;
  std::size_t completion_capacity = 0;
  std::size_t group_capacity = 0;
  std::size_t producer_capacity = 0;
  std::size_t conversion_scratch_float_capacity = 0;
  // Maximum one-operation device summary workspace across the actual full
  // prefill partitions (including shifted ragged chunks) and decode shapes.
  std::size_t gpu_attention_workspace_bytes = 0;
  DenseTransformerCpuRoutedCapacity cpu_routed;
};

void validate_dense_transformer_step_geometry(
    const DenseTransformerExecutionModel &model, std::size_t token_count);

bool dense_transformer_request_fits_sequence(
    const DenseTransformerExecutionModel &model, std::size_t prompt_tokens,
    std::size_t maximum_new_tokens) noexcept;

std::size_t dense_transformer_gemm_target_width(std::size_t output_width,
                                                std::size_t planned_root_count,
                                                std::size_t alignment);

std::size_t dense_transformer_gemm_job_count(std::size_t output_width,
                                             std::size_t planned_root_count,
                                             std::size_t alignment);

// Source-geometry projection, also used by recurrent-only requests. A null
// paged geometry is valid exactly when the selected model has no paged layers;
// the caller supplies its authoritative committed/prepared token prefix.
DenseTransformerPhysicalRequirements plan_dense_transformer_step(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig *paged_geometry, std::size_t committed_tokens,
    std::size_t token_count, std::size_t gemm_split_capacity,
    bool include_cpu_feed_forward_workspace = true,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits,
    bool bidirectional_canvas = false);

DenseTransformerPhysicalRequirements plan_dense_transformer_step(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvState &paged_kv, std::size_t token_count,
    std::size_t gemm_split_capacity,
    bool include_cpu_feed_forward_workspace = true,
    std::optional<std::size_t> projected_committed = std::nullopt,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits,
    bool bidirectional_canvas = false);

// Same declared request envelope with selected real geometry and a retained
// token prefix. Null geometry represents a recurrent-only sequence.
DenseTransformerPhysicalRequirements plan_dense_transformer_request(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig *paged_geometry, std::size_t retained_tokens,
    std::size_t prompt_tokens, std::size_t maximum_new_tokens,
    std::size_t prefill_chunk_tokens, std::size_t gemm_split_capacity,
    bool include_cpu_feed_forward_workspace = true,
    bool mutable_kv_placement = false,
    std::size_t recording_granularity_pages = 0,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits,
    const RequestPagedKvConfig *planned_attention_geometry = nullptr,
    std::size_t maximum_verification_rows = 1);

// Independent service maxima do not promise an illegal prompt+completion
// combination beyond the model context. Resolve the largest legal request
// envelope using the same actual geometry and request recipe as admission.
DenseTransformerPhysicalRequirements plan_dense_transformer_service_request(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig *paged_geometry,
    std::size_t maximum_prompt_tokens, std::size_t maximum_new_tokens,
    std::size_t maximum_rows, std::size_t gemm_split_capacity,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits,
    bool include_cpu_feed_forward_workspace = true,
    bool mutable_kv_placement = false);

DenseTransformerPhysicalRequirements plan_dense_transformer_request(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvState &request_state, std::size_t prompt_tokens,
    std::size_t maximum_new_tokens, std::size_t prefill_chunk_tokens,
    std::size_t gemm_split_capacity,
    bool include_cpu_feed_forward_workspace = true,
    bool mutable_kv_placement = false,
    const RequestPagedKvConfig *planned_attention_geometry = nullptr,
    std::optional<std::size_t> projected_committed = std::nullopt,
    std::size_t recording_granularity_pages = 0,
    DenseTransformerOutputDemand output_demand =
        DenseTransformerOutputDemand::FullLogits,
    std::size_t maximum_verification_rows = 1);

// Current step, current providers only; CPU-resident layers need no GPU
// summary.
std::size_t plan_dense_transformer_gpu_attention_workspace(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvState &request, std::size_t rows,
    bool include_cpu_layers = false,
    std::size_t recording_granularity_pages = 0);

// Initialization envelope for a bounded token horizon. The caller supplies
// the actual physical KV geometry and the largest serving row shape.
// Includes interior sliding-window alignment peaks, not just the endpoint.
// A positive recording granularity reserves the rounded rectangular GPU grid;
// zero retains the exact-task envelope for owners not yet using that grid.
std::size_t plan_dense_transformer_gpu_attention_workspace_envelope(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig &geometry, std::size_t rows,
    std::size_t token_end, bool include_cpu_layers = false,
    std::size_t recording_granularity_pages = 0,
    std::optional<std::size_t> semantic_layer = std::nullopt);

} // namespace vulformer
