#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/cpu_provider/cpu_ple_workspace.hpp"
#include "execution/cpu_provider/cpu_routed_workspace.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "transformer_gated_delta_workspace.hpp"
#include "transformer_mla_cpu_workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace vulformer {
// CPU allocation/prechecks and each request consume this same layer inventory.
// Physical row envelopes need not share a layer or a logical head grouping.
RequestPagedKvConfig plan_dense_transformer_paged_kv_geometry(
    const TransformerExecutionConfig &config) {
  const auto dimension = [](std::size_t value) {
    const auto result = checked::try_narrow<int>(value);
    if (!result || result.value() <= 0)
      throw std::overflow_error(
          "Transformer paged KV dimension is not representable");
    return result.value();
  };
  RequestPagedKvConfig result;
  const auto paged_layers =
      checked::try_narrow<int>(config.paged_attention_layer_count());
  if (!paged_layers)
    throw std::overflow_error(
        "Transformer paged layer count is not representable");
  result.layer_count = paged_layers.value();
  result.kv_head_count = 1;
  result.layer_geometry.reserve(result.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    if (!config.paged_attention_index(layer))
      continue;
    const auto storage = config.layer_kv_storage.empty()
                             ? layer
                             : config.layer_kv_storage.at(layer);
    const auto mapped_storage = config.paged_attention_index(storage);
    const auto storage_index = mapped_storage
                                   ? checked::try_narrow<int>(*mapped_storage)
                                   : checked::Result<int>::failure();
    if (!storage_index)
      throw std::overflow_error(
          "Transformer KV storage index is not representable");
    RequestPagedKvLayerConfig geometry{
        dimension(config.kv_heads(layer)),
        dimension(config.attention_reader_dimension(layer)),
        dimension(config.kv_storage_value_dimension(layer)),
        storage_index.value()};
    result.key_head_dim =
        std::max(result.key_head_dim, geometry.key_row_width());
    result.value_head_dim =
        std::max(result.value_head_dim, geometry.value_row_width());
    result.layer_geometry.push_back(geometry);
  }
  return result;
}

namespace {

struct AttentionShapeCapacity {
  std::size_t roots = 0;
  std::size_t gpu_workspace_bytes = 0;
};

// Select computation of the consumed result; this changes neither execution
// placement nor its numerical/capacity policy.
enum class AttentionCapacityOutput { RootsAndGpuWorkspace, GpuWorkspaceOnly };

// Evaluate every semantic layer at this exact chunk shape; the device summary
// allocation is local to one operation, not proportional to full KV payload.
AttentionShapeCapacity attention_shape_capacity(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig &geometry, std::size_t rows,
    std::size_t committed, bool mutable_kv_placement = false,
    bool cover_prefix_positions = false, std::size_t first_position = 0,
    std::size_t recording_granularity_pages = 0,
    std::optional<std::size_t> semantic_layer = std::nullopt,
    AttentionCapacityOutput output = AttentionCapacityOutput::RootsAndGpuWorkspace,
    bool bidirectional_canvas = false) {
  const auto int_max =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  const auto end = checked::try_add(committed, rows);
  if (!rows || committed > int_max || rows > int_max ||
      (cover_prefix_positions && first_position > committed) || !end ||
      end.value() > int_max)
    throw std::overflow_error(
        "dense Transformer request position is not representable");
  std::vector<int> positions;
  if (output == AttentionCapacityOutput::RootsAndGpuWorkspace ||
      !recording_granularity_pages) {
    positions.resize(rows);
    std::iota(positions.begin(), positions.end(), static_cast<int>(committed));
  }
  AttentionShapeCapacity maximum;
  if (semantic_layer && *semantic_layer >= model.config().layer_count)
    throw std::invalid_argument("attention capacity layer is out of range");
  const auto first_layer = semantic_layer.value_or(0);
  const auto last_layer =
      semantic_layer ? *semantic_layer + 1 : model.config().layer_count;
  for (std::size_t layer = first_layer; layer < last_layer; ++layer) {
    const auto paged_layer = model.config().paged_attention_index(layer);
    if (!paged_layer)
      continue;
    const auto head = model.config().attention_reader_dimension(layer);
    const bool gpu =
        geometry.residency_for_layer(static_cast<int>(*paged_layer)) ==
        KvPageResidencyTier::Gpu;
    const std::array tiles{
        gpu ? geometry.tokens_per_page : kCpuPagedCachedAttentionTileTokens,
        gpu ? kCpuPagedCachedAttentionTileTokens : geometry.tokens_per_page};
    for (std::size_t domain = 0; domain < (mutable_kv_placement ? 2 : 1);
         ++domain) {
      const bool gpu_domain = domain == 0 ? gpu : !gpu;
      CpuFloat32PagedCachedAttentionConfig attention{
          static_cast<int>(rows),
          static_cast<int>(model.config().query_heads(layer)),
          static_cast<int>(model.config().kv_heads(layer)),
          static_cast<int>(head),
          static_cast<int>(head),
          model.config().layer_is_sliding(layer)
              ? PagedCachedAttentionVisibility::SlidingCausal
              : PagedCachedAttentionVisibility::FullCausal,
          static_cast<int>(model.config().attention_sliding_window(layer)),
          model.config().attention_scale > 0.0f
              ? model.config().attention_scale
              : 1.0f / std::sqrt(static_cast<float>(head)),
          model.config().attention_softcap > 0.0f
              ? AttentionScoreTransform::Softcap
              : AttentionScoreTransform::None,
          model.config().attention_softcap,
          tiles[domain]};
      attention.bidirectional_canvas = bidirectional_canvas;
      if (!gpu_domain)
        attention.selected_groups = model.attention_selected_groups(layer);
      if (!gpu_domain && output == AttentionCapacityOutput::GpuWorkspaceOnly)
        continue; // CPU roots are not part of a GPU byte requirement.
      std::size_t tasks = 0;
      if (output == AttentionCapacityOutput::RootsAndGpuWorkspace ||
          !recording_granularity_pages) {
        // Resident GPU tasks restart at physical page boundaries. Full
        // request planning still needs those roots, including sliding peaks;
        // a workspace-only recorded grid does not consume that enumeration.
        const auto page_tokens = gpu_domain ? geometry.tokens_per_page : 0;
        tasks = cover_prefix_positions
            ? paged_cached_attention_peak_task_count(
                  attention, static_cast<int>(first_position),
                  static_cast<int>(committed), 1, page_tokens)
            : paged_cached_attention_task_count(attention, positions, page_tokens);
        maximum.roots = std::max(maximum.roots, tasks);
      }
      if (!gpu_domain)
        continue;
      if (recording_granularity_pages) {
        maximum.gpu_workspace_bytes = std::max(
            maximum.gpu_workspace_bytes,
            paged_cached_attention_summary_grid_envelope(
                attention, end.value(), model.config().maximum_sequence_length,
                geometry.tokens_per_page, recording_granularity_pages)
                .workspace_bytes);
        continue;
      }
      const auto summary_elements = checked::try_multiply(tasks, 2 + head);
      if (!summary_elements)
        throw std::overflow_error("GPU attention summary capacity overflows");
      const auto summary_bytes =
          checked::try_multiply(summary_elements.value(), sizeof(float));
      if (!summary_bytes)
        throw std::overflow_error("GPU attention summary bytes overflow");
      maximum.gpu_workspace_bytes =
          std::max(maximum.gpu_workspace_bytes, summary_bytes.value());
    }
  }
  return maximum;
}

} // namespace

std::size_t plan_dense_transformer_gpu_attention_workspace(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvState &request, std::size_t rows,
    bool include_cpu_layers, std::size_t recording_granularity_pages) {
  return attention_shape_capacity(model, request.config(), rows,
                                  request.committed_tokens(),
                                  include_cpu_layers, false, 0,
                                  recording_granularity_pages, std::nullopt,
                                  AttentionCapacityOutput::GpuWorkspaceOnly)
      .gpu_workspace_bytes;
}

std::size_t plan_dense_transformer_gpu_attention_workspace_envelope(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig &geometry, std::size_t rows,
    std::size_t token_end, bool include_cpu_layers,
    std::size_t recording_granularity_pages,
    std::optional<std::size_t> semantic_layer) {
  if (token_end < rows)
    throw std::invalid_argument("attention envelope ends before its rows");
  return attention_shape_capacity(model, geometry, rows, token_end - rows,
                                  include_cpu_layers, true, 0,
                                  recording_granularity_pages, semantic_layer,
                                  AttentionCapacityOutput::GpuWorkspaceOnly)
      .gpu_workspace_bytes;
}

void validate_dense_transformer_step_geometry(
    const DenseTransformerExecutionModel &model, std::size_t token_count) {
  const auto &config = model.config();
  const auto int_max =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!token_count || !config.head_dimension || token_count > int_max ||
      config.vocabulary_size > int_max || config.hidden_width > int_max ||
      config.intermediate_width > int_max || config.layer_count > int_max ||
      config.query_head_count > int_max || config.kv_head_count > int_max ||
      config.head_dimension > int_max ||
      config.kv_head_count > int_max / config.head_dimension)
    throw std::overflow_error(
        "dense Transformer execution geometry is not representable");
}

bool dense_transformer_request_fits_sequence(
    const DenseTransformerExecutionModel &model, std::size_t prompt_tokens,
    std::size_t maximum_new_tokens) noexcept {
  if (!prompt_tokens)
    return false;
  const auto generated_after_prompt = cached_generated_input_count(maximum_new_tokens);
  return prompt_tokens <= model.config().maximum_sequence_length &&
         generated_after_prompt <=
             model.config().maximum_sequence_length - prompt_tokens;
}

std::size_t dense_transformer_gemm_target_width(std::size_t output_width,
                                                std::size_t planned_root_count,
                                                std::size_t alignment) {
  if (!output_width || !planned_root_count || !alignment)
    throw std::invalid_argument("invalid dense Transformer GEMM split");
  const auto numerator = checked::try_add(output_width, planned_root_count - 1);
  if (!numerator)
    throw std::overflow_error("dense Transformer GEMM split overflow");
  const auto capacity_width = numerator.value() / planned_root_count;
  const auto minimum = std::max<std::size_t>(64, capacity_width);
  const auto aligned_numerator = checked::try_add(minimum, alignment - 1);
  if (!aligned_numerator)
    throw std::overflow_error("dense Transformer GEMM alignment overflow");
  const auto aligned_units = aligned_numerator.value() / alignment;
  const auto result = checked::try_multiply(aligned_units, alignment);
  if (!result)
    throw std::overflow_error("dense Transformer GEMM alignment overflow");
  return result.value();
}

std::size_t dense_transformer_gemm_job_count(std::size_t output_width,
                                             std::size_t planned_root_count,
                                             std::size_t alignment) {
  const auto width =
      std::min(output_width, dense_transformer_gemm_target_width(
                                 output_width, planned_root_count, alignment));
  const auto numerator = checked::try_add(output_width, width - 1);
  if (!numerator)
    throw std::overflow_error("dense Transformer GEMM job-count overflow");
  return numerator.value() / width;
}

CpuPhysicalBatcherConfig plan_dense_transformer_cpu_physical_batcher(
    const TransformerExecutionConfig &config, std::size_t max_members,
    std::size_t max_rows, std::size_t max_n_jobs,
    DenseTransformerOutputDemand output_demand) {
  const auto query =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto kv =
      checked::try_multiply(config.kv_head_count, config.head_dimension);
  if (!query || !kv)
    throw std::overflow_error("dense Transformer physical width overflows");
  // Native source-only queries may precede per-layer normalization. Global
  // widths already cover absent overrides; include actual overrides when the
  // source supplied them without fabricating a physical profile.
  const auto layer_ffn = config.layer_intermediate_width.empty()
                             ? 0
                             : config.widest_dense_feed_forward();
  auto max_k = std::max({config.hidden_width, config.intermediate_width,
                         config.dense_intermediate_width, layer_ffn,
                         query.value(), kv.value()});
  if (config.mla_attention) {
    const auto &mla = *config.mla_attention;
    max_k = std::max({max_k, mla.raw_query_width(), mla.raw_key_width(),
                      mla.query_low_rank_width(), mla.output_width(),
                      mla.projection().latent_width});
  }
  auto max_n =
      std::max({max_k,
                transformer_terminal_output_width(
                    config.hidden_width, config.vocabulary_size, output_demand),
                config.expert_count});
  if (config.attention_query_gate)
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      if (config.paged_attention_index(layer))
        max_n = std::max(max_n, config.query_weight_width(layer));
  if (config.gated_delta) {
    max_k = std::max(max_k, config.gated_delta->value_width());
    max_n = std::max({max_n, config.gated_delta->qkvz_width(),
                      config.gated_delta->beta_decay_width()});
  }
  return {max_members, max_rows, max_k, max_n, max_n_jobs};
}

namespace {
template <class Weight>
void include_cpu_projection(CpuPhysicalBatcherConfig &result,
                            const Weight &weight, std::size_t consumed_n,
                            CpuTransformerGemmPolicy policy) {
  result.max_k = std::max(result.max_k, weight.logical_k());
  result.max_n = std::max(result.max_n, consumed_n);
  if constexpr (std::is_same_v<Weight, TransformerWeightParameter>)
    result.block32_int16_input |=
        cpu_transformer_gemm_uses_block32_int16(weight, policy);
  else if constexpr (std::is_same_v<Weight, Mxfp4WeightBinding>)
    result.block32_int16_input |=
        cpu_mxfp4_gemm_uses_block32_int16(weight, policy);
}
} // namespace

// Encoded source and materialized model queries share actual expert geometry.
CpuPhysicalBatcherConfig plan_dense_transformer_cpu_physical_batcher(
    const TransformerExecutionConfig &config, std::size_t max_members,
    std::size_t max_rows, std::size_t max_n_jobs,
    const TransformerPackedExpertAuthority *authority,
    CpuTransformerGemmPolicy policy,
    DenseTransformerOutputDemand output_demand) {
  auto result = plan_dense_transformer_cpu_physical_batcher(
      config, max_members, max_rows, max_n_jobs, output_demand);
  for (std::size_t index = 0; index < config.layer_count; ++index) {
    if (config.has_routed_experts(index) && authority) {
      const auto experts = authority->expert_layer(index);
      for (const auto weights : {experts.mlp1, experts.mlp2})
        for (const auto &weight : weights)
          include_cpu_projection(result, weight, weight.logical_n(), policy);
      // Noninterleaved fused weights are consumed as two I-wide projections;
      // their 2I source extent is not an executed output bank requirement.
      for (const auto &weight : experts.gguf_mlp1)
        include_cpu_projection(result, weight,
                               experts.gate_up_interleaved ||
                                       !experts.gguf_up.empty()
                                   ? weight.logical_n()
                                   : config.intermediate_width,
                               policy);
      for (const auto weights : {experts.gguf_up, experts.gguf_mlp2})
        for (const auto &weight : weights)
          include_cpu_projection(result, weight, weight.logical_n(), policy);
    }
  }
  return result;
}

// Reserve converted input only for actual physical projection consumers. The
// factory owns eligibility; this inventory owns bank demand across model layers.
CpuPhysicalBatcherConfig plan_dense_transformer_cpu_physical_batcher(
    const DenseTransformerExecutionModel &model, std::size_t max_members,
    std::size_t max_rows, std::size_t max_n_jobs,
    CpuTransformerGemmPolicy policy,
    DenseTransformerOutputDemand output_demand) {
  const auto &config = model.config();
  auto result = plan_dense_transformer_cpu_physical_batcher(
      config, max_members, max_rows, max_n_jobs,
      model.packed_expert_authority().get(), policy, output_demand);
  const auto include = [&](const TransformerWeightParameter &weight) {
    include_cpu_projection(result, weight, weight.logical_n(), policy);
  };
  if (output_demand == DenseTransformerOutputDemand::FullLogits)
    include(model.global().lm_head);
  for (std::size_t index = 0; index < config.layer_count; ++index) {
    const auto &layer = model.layer(index);
    if (layer.gated_delta) {
      for (const auto &[role, source] : layer.gated_delta->projections())
        if (source) include(*source);
    } else {
      include(layer.query_weight);
    }
    if (!layer.gated_delta && !config.uses_resident_kv(index)) {
      include(layer.key_weight);
      if (layer.value_weight)
        include(*layer.value_weight);
    }
    include(layer.output_weight);
    if (config.has_dense_feed_forward(index)) {
      include(layer.gate_weight);
      include(layer.up_weight);
      include(layer.down_weight);
    }
  }
  return result;
}

CpuRoutedWorkspacePlan plan_dense_transformer_cpu_routed_workspace(
    const TransformerExecutionConfig &config, std::size_t rows,
    ActivationStorageMode storage) {
  if (!config.has_routed_experts())
    throw std::invalid_argument("CPU routed workspace requires routed experts");
  return CpuRoutedWorkspacePlan(
      {rows, config.hidden_width, config.intermediate_width,
       config.expert_count, config.active_expert_count,
       config.shared_expert_gate && config.combines_dense_and_routed_experts(),
       config.cpu_float32_intermediates ? ActivationStorageMode::Float32
                                        : storage,
       config.cpu_expert_contribution_order});
}

// Compose actual resource amounts with canonical checked arithmetic. Failure
// leaves both operands unchanged and cannot wrap a caller's capacity credit.
std::optional<DenseTransformerCpuRoutedCapacity>
DenseTransformerCpuRoutedCapacity::try_add(
    const DenseTransformerCpuRoutedCapacity &other) const noexcept {
  const auto provisional = checked::try_add(provisional_float_capacity,
                                            other.provisional_float_capacity);
  const auto rows = checked::try_add(routed_rows, other.routed_rows);
  const auto workspace = checked::try_add(workspace_float_capacity,
                                          other.workspace_float_capacity);
  if (!provisional || !rows || !workspace)
    return std::nullopt;
  return DenseTransformerCpuRoutedCapacity{provisional.value(), rows.value(),
                                           workspace.value()};
}

// Each independently supplied ceiling remains authoritative; spare capacity
// in one region cannot excuse overdraw of another region.
bool DenseTransformerCpuRoutedCapacity::fits(
    const DenseTransformerCpuRoutedCapacity &limits) const noexcept {
  return provisional_float_capacity <= limits.provisional_float_capacity &&
         routed_rows <= limits.routed_rows &&
         workspace_float_capacity <= limits.workspace_float_capacity;
}

std::size_t dense_transformer_conversion_scratch_float_elements(
    const TransformerExecutionConfig &config, std::size_t rows,
    ActivationStorageMode storage) {
  std::size_t conversion_scratch = 0;
  if (storage != ActivationStorageMode::Float32) {
    for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
      const auto total = checked::try_add(
          conversion_scratch, activation_qkv_conversion_scratch_float_elements(
                                  storage, 1, rows,
                                  config.query_projection_width(layer),
                                  config.kv_projection_width(layer)));
      if (!total)
        throw std::overflow_error(
            "dense Transformer conversion scratch capacity overflow");
      conversion_scratch = total.value();
    }
  }
  return conversion_scratch;
}

DenseTransformerPhysicalRequirements plan_dense_transformer_step(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvState &paged, std::size_t token_count,
    std::size_t gemm_split_capacity, bool include_cpu_feed_forward_workspace,
    std::optional<std::size_t> projected_committed,
    DenseTransformerOutputDemand output_demand, bool bidirectional_canvas) {
  const auto physical_committed =
      static_cast<std::size_t>(paged.committed_tokens());
  if (projected_committed && *projected_committed > physical_committed)
    throw std::invalid_argument("projected KV prefix exceeds committed KV");
  return plan_dense_transformer_step(
      model, &paged.config(), projected_committed.value_or(physical_committed),
      token_count, gemm_split_capacity, include_cpu_feed_forward_workspace,
      output_demand, bidirectional_canvas);
}

DenseTransformerPhysicalRequirements
plan_dense_transformer_step(const DenseTransformerExecutionModel &model,
                            const RequestPagedKvConfig *geometry,
                            std::size_t committed, std::size_t token_count,
                            std::size_t gemm_split_capacity,
                            bool include_cpu_feed_forward_workspace,
                            DenseTransformerOutputDemand output_demand,
                            bool bidirectional_canvas) {
  if (static_cast<bool>(geometry) !=
          (model.config().paged_attention_layer_count() != 0) ||
      (geometry && static_cast<std::size_t>(geometry->layer_count) !=
                       model.config().paged_attention_layer_count()))
    throw std::invalid_argument(
        "Transformer capacity geometry differs from selected paged layers");
  const auto output_elements = checked::try_multiply(
      token_count, transformer_terminal_output_width(
                       model.config().hidden_width,
                       model.config().vocabulary_size, output_demand));
  validate_dense_transformer_step_geometry(model, token_count);
  if (!gemm_split_capacity ||
      committed > model.config().maximum_sequence_length ||
      token_count > model.config().maximum_sequence_length - committed ||
      !output_elements)
    throw std::runtime_error("invalid dense Transformer physical plan");
  const auto attention =
      geometry
          ? attention_shape_capacity(model, *geometry, token_count, committed,
                                     false, false, 0, 0, std::nullopt,
                                     AttentionCapacityOutput::RootsAndGpuWorkspace,
                                     bidirectional_canvas)
          : AttentionShapeCapacity{};
  const std::array gemm_shapes{
      std::pair<std::size_t, std::size_t>{model.config().hidden_width,
                                          model.config().head_dimension},
      std::pair<std::size_t, std::size_t>{model.config().kv_head_count *
                                              model.config().head_dimension,
                                          model.config().head_dimension},
      std::pair<std::size_t, std::size_t>{model.config().hidden_width, 1},
      std::pair<std::size_t, std::size_t>{model.config().intermediate_width, 1},
      std::pair<std::size_t, std::size_t>{
          std::max(model.config().intermediate_width,
                   model.config().dense_intermediate_width),
          1},
      std::pair<std::size_t, std::size_t>{
          std::max(model.config().expert_count, std::size_t{1}), 1},
      std::pair<std::size_t, std::size_t>{
          output_demand == DenseTransformerOutputDemand::FullLogits
              ? model.config().vocabulary_size
              : 0,
          1}};
  std::size_t maximum_gemm_roots = 0;
  for (const auto [width, alignment] : gemm_shapes)
    if (width)
      maximum_gemm_roots = std::max(maximum_gemm_roots,
                                    dense_transformer_gemm_job_count(
                                        width, gemm_split_capacity, alignment));
  const bool cpu_mla = include_cpu_feed_forward_workspace &&
                       model.config().mla_attention.has_value();
  if (cpu_mla) {
    const auto physical = plan_dense_transformer_cpu_physical_batcher(
        model, 1, token_count, gemm_split_capacity, {}, output_demand);
    maximum_gemm_roots = std::max(maximum_gemm_roots,
                                  dense_transformer_gemm_job_count(
                                      physical.max_n, gemm_split_capacity, 1));
  }
  const auto conversion_scratch =
      cpu_mla ? std::size_t{0}
              : dense_transformer_conversion_scratch_float_elements(
                    model.config(), token_count, model.activation_storage());
  bool gpu_mla_bridge = false;
  if (cpu_mla && geometry)
    for (std::size_t layer = 0; layer < model.config().layer_count; ++layer)
      gpu_mla_bridge |=
          geometry->residency_for_layer(static_cast<int>(layer)) ==
          KvPageResidencyTier::Gpu;
  const auto mla_elements =
      cpu_mla ? TransformerMlaCpuWorkspacePlan(token_count,
                                               *model.config().mla_attention,
                                               gpu_mla_bridge)
                    .float_elements()
              : std::size_t{0};
  std::size_t routed_elements = 0;
  std::size_t routed_rows = 0;
  if (include_cpu_feed_forward_workspace &&
      model.config().has_routed_experts() &&
      (!geometry || geometry->residency == KvPageResidencyTier::Cpu)) {
    const auto routed = plan_dense_transformer_cpu_routed_workspace(
        model.config(), token_count, model.activation_storage());
    routed_elements = routed.float_elements();
    routed_rows = routed.selection_capacity();
  }
  // PLE admission consumes the same selected owner as semantic allocation.
  std::size_t ple_elements = 0;
  if (include_cpu_feed_forward_workspace && model.config().ple_enabled) {
    const auto &c = model.config();
    ple_elements =
        CpuPleWorkspacePlan(token_count, c.layer_count, c.hidden_width,
                            c.ple_width, model.activation_storage(),
                            c.ple_conditioning_final_store_only)
            .float_elements();
  }
  const auto recurrent_elements =
      include_cpu_feed_forward_workspace && model.config().gated_delta
          ? TransformerGatedDeltaWorkspacePlan::for_model(token_count, model)
                    .bytes() /
                sizeof(float)
          : std::size_t{0};
  const auto ffn_scratch = checked::try_add(routed_elements, ple_elements);
  const auto selected_scratch =
      ffn_scratch
          ? checked::try_add(checked_add(mla_elements, recurrent_elements),
                             ffn_scratch.value())
          : checked::Result<std::size_t>::failure();
  const auto scratch =
      selected_scratch
          ? checked::try_add(conversion_scratch, selected_scratch.value())
          : checked::Result<std::size_t>::failure();
  if (!scratch)
    throw std::overflow_error(
        "dense Transformer provisional scratch overflows");
  const auto provisional =
      checked::try_add(output_elements.value(), scratch.value());
  if (!provisional)
    throw std::overflow_error(
        "dense Transformer provisional capacity overflow");
  return {provisional.value(),
          maximum_gemm_roots,
          attention.roots,
          std::max(maximum_gemm_roots, attention.roots),
          1,
          1,
          1,
          1,
          conversion_scratch,
          attention.gpu_workspace_bytes,
          routed_elements
              ? DenseTransformerCpuRoutedCapacity{provisional.value() -
                                                      routed_elements,
                                                  routed_rows, routed_elements}
              : DenseTransformerCpuRoutedCapacity{}};
}

DenseTransformerPhysicalRequirements plan_dense_transformer_service_request(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig *paged_geometry,
    std::size_t maximum_prompt_tokens, std::size_t maximum_new_tokens,
    std::size_t maximum_rows, std::size_t gemm_split_capacity,
    DenseTransformerOutputDemand output_demand,
    bool include_cpu_feed_forward_workspace, bool mutable_kv_placement) {
  const auto prompt =
      std::min(maximum_prompt_tokens, model.config().maximum_sequence_length);
  if (!prompt || !maximum_rows)
    throw std::invalid_argument(
        "dense Transformer service request limits are zero");
  // The final generated token is output, not another cached input.
  const auto completion =
      std::min(maximum_new_tokens,
               checked_add(model.config().maximum_sequence_length - prompt,
                           std::size_t{1}));
  return plan_dense_transformer_request(
      model, paged_geometry, 0, prompt, completion,
      std::min(maximum_rows, prompt), gemm_split_capacity, include_cpu_feed_forward_workspace,
      mutable_kv_placement, 0,
      output_demand);
}

// Bound only the pending suffix and decode work around current committed KV.
DenseTransformerPhysicalRequirements plan_dense_transformer_request(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvState &request_state, std::size_t prompt_tokens,
    std::size_t maximum_new_tokens, std::size_t prefill_chunk_tokens,
    std::size_t gemm_split_capacity, bool include_cpu_feed_forward_workspace,
    bool mutable_kv_placement,
    const RequestPagedKvConfig *planned_attention_geometry,
    std::optional<std::size_t> projected_committed,
    std::size_t recording_granularity_pages,
    DenseTransformerOutputDemand output_demand,
    std::size_t maximum_verification_rows) {
  const auto physical_committed =
      static_cast<std::size_t>(request_state.committed_tokens());
  if (projected_committed && *projected_committed > physical_committed)
    throw std::invalid_argument("projected KV prefix exceeds committed KV");
  const auto retained = projected_committed.value_or(physical_committed);
  return plan_dense_transformer_request(
      model, &request_state.config(), retained, prompt_tokens,
      maximum_new_tokens, prefill_chunk_tokens, gemm_split_capacity,
      include_cpu_feed_forward_workspace, mutable_kv_placement,
      recording_granularity_pages, output_demand, planned_attention_geometry,
      maximum_verification_rows);
}

DenseTransformerPhysicalRequirements plan_dense_transformer_request(
    const DenseTransformerExecutionModel &model,
    const RequestPagedKvConfig *paged_geometry, std::size_t retained,
    std::size_t prompt_tokens, std::size_t maximum_new_tokens,
    std::size_t prefill_chunk_tokens, std::size_t gemm_split_capacity,
    bool include_cpu_feed_forward_workspace, bool mutable_kv_placement,
    std::size_t recording_granularity_pages,
    DenseTransformerOutputDemand output_demand,
    const RequestPagedKvConfig *planned_attention_geometry,
    std::size_t maximum_verification_rows) {
  if (!dense_transformer_request_fits_sequence(model, prompt_tokens,
                                               maximum_new_tokens) ||
      !prefill_chunk_tokens || retained >= prompt_tokens)
    throw std::invalid_argument("invalid dense Transformer request plan");
  const auto first_rows =
      std::min(prefill_chunk_tokens, prompt_tokens - retained);
  auto requirements = plan_dense_transformer_step(
      model, paged_geometry, retained, first_rows, gemm_split_capacity,
      include_cpu_feed_forward_workspace, output_demand);

  // CPU workspace follows the actual selected request state. Only attention's
  // future residency envelope uses the optional restoration/placement geometry.
  const auto *attention_geometry =
      planned_attention_geometry ? planned_attention_geometry : paged_geometry;

  // Ready-row sharing can shorten any earlier chunk. Therefore a later
  // full-width chunk need not start at a multiple of prefill_chunk_tokens.
  // Charge the existing page-aware prefix envelope, including sliding-window
  // edge pages, before authorizing any such legal partition of the prompt.
  const auto prefill_shape =
      attention_geometry
          ? attention_shape_capacity(model, *attention_geometry, first_rows,
                                     prompt_tokens - first_rows,
                                     mutable_kv_placement, true, 0,
                                     recording_granularity_pages)
          : AttentionShapeCapacity{};
  std::size_t maximum_attention_roots = prefill_shape.roots;
  std::size_t maximum_gpu_attention_workspace_bytes =
      prefill_shape.gpu_workspace_bytes;
  if (maximum_new_tokens > 1 && attention_geometry) {
    // Full causal work peaks at the last position; a saturated sliding
    // window repeats after one page cycle. The shared peak owner covers the
    // exact reachable decode interval without one full layer scan per token.
    const auto last_committed =
        checked::try_add(prompt_tokens, maximum_new_tokens - 2);
    if (!last_committed)
      throw std::overflow_error("dense Transformer request horizon overflows");
    const auto verification_rows =
        std::min(maximum_verification_rows, maximum_new_tokens - 1);
    if (!verification_rows)
      throw std::invalid_argument("target verification row ceiling is zero");
    if (verification_rows > first_rows) {
      // Provisional output, conversion and expert workspace grow by row
      // count. Price their largest legal invocation through the same owner.
      requirements = plan_dense_transformer_step(
          model, paged_geometry, last_committed.value() - verification_rows + 1,
          verification_rows, gemm_split_capacity,
          include_cpu_feed_forward_workspace, output_demand);
    }
    const auto shape = attention_shape_capacity(
        model, *attention_geometry, verification_rows,
        last_committed.value() - verification_rows + 1,
        mutable_kv_placement, true, prompt_tokens, recording_granularity_pages);
    maximum_attention_roots = std::max(maximum_attention_roots, shape.roots);
    maximum_gpu_attention_workspace_bytes = std::max(
        maximum_gpu_attention_workspace_bytes, shape.gpu_workspace_bytes);
  }
  requirements.maximum_attention_roots = maximum_attention_roots;
  requirements.gpu_attention_workspace_bytes =
      maximum_gpu_attention_workspace_bytes;
  requirements.external_root_capacity =
      std::max(requirements.maximum_gemm_roots, maximum_attention_roots);
  return requirements;
}

} // namespace vulformer
