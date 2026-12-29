#include "transformer_converted_input_requirements.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "core/checked/checked.hpp"
#include "execution/vulkan_provider/quantized_vulkan_input_layout.hpp"
#include "execution/vulkan_provider/quantized_vulkan_physical_layout.hpp"
#include "transformer_packed_expert_projection.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace vulformer {
namespace {
std::size_t require_extent(checked::Result<std::size_t> result,
                           const char *reason) {
  if (!result)
    throw std::overflow_error(reason);
  return result.value();
}
std::size_t packed_projection_rows(const TransformerVulkanExecutionProfile &profile,
                                   std::size_t rows) {
  const auto &qwen4 = profile.qwen4_source();
  return qwen4 ? require_extent(
      checked::try_multiply(rows, std::max(std::size_t{1}, qwen4->packed_draft_stream_count())),
      "Qwen 4 draft packed rows overflow") : rows;
}
std::size_t
projection_row_tiles(const TransformerVulkanExecutionProfile &profile,
                     std::size_t rows, std::size_t batch_rows) {
  return profile.has_packed_projection_weights()
             ? require_extent(
                   checked::try_add(std::max(rows, batch_rows),
                                    kQuantizedVulkanMaximumPhysicalRows - 1),
                   "packed projection row tile count overflows") /
                   kQuantizedVulkanMaximumPhysicalRows
             : std::size_t{1};
}
} // namespace

std::size_t
transformer_projection_stage_count(const TransformerExecutionConfig &config) {
  constexpr std::size_t ordinary_inputs = 3, recurrent_inputs = 4;
  constexpr std::size_t dense_post = 4, ple_projections = 2;
  const auto inputs = config.gated_delta ? recurrent_inputs : ordinary_inputs;
  return inputs + dense_post + (config.ple_enabled ? ple_projections : 0) +
         (config.mla_attention && config.mla_attention->query_low_rank_width()
              ? 1
              : 0);
}

std::size_t transformer_packed_projection_scratch_operations(
    const TransformerVulkanExecutionProfile &profile, std::size_t lanes,
    std::size_t maximum_rows, std::size_t maximum_batch_rows) {
  if (!profile.has_packed_projection_weights())
    return 0;
  const auto row_tiles = projection_row_tiles(
      profile, packed_projection_rows(profile, maximum_rows),
      packed_projection_rows(profile, maximum_batch_rows));
  const auto stages = require_extent(
      checked::try_multiply(
          lanes, transformer_projection_stage_count(profile.config())),
      "packed GEMM operation capacity overflows");
  return require_extent(checked::try_multiply(stages, row_tiles),
                        "packed GEMM row tile operation capacity overflows");
}

TransformerPackedOperationInventory::TransformerPackedOperationInventory(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t resource_lanes, std::size_t maximum_rows,
    std::size_t maximum_batch_rows, std::size_t finalization_lanes,
    const VulkanExpertBatchCapacity &experts)
    : row_tiles_(
          projection_row_tiles(profile, maximum_rows, maximum_batch_rows)),
      ordered_(profile.supports_ordered_evaluation(request_slots) ||
               (request_slots > 1 && profile.supports_ordered_evaluation(1))) {
  const auto scratch = transformer_packed_projection_scratch_operations(
      profile, resource_lanes, maximum_rows, maximum_batch_rows);
  finalization_ =
      require_extent(checked::try_multiply(finalization_lanes, row_tiles_),
                     "packed finalization tile capacity overflows");
  const auto ordinary =
      ordered_
          ? require_extent(
                checked::try_multiply(scratch, profile.config().layer_count),
                "packed evaluation operation capacity overflows")
          : scratch;
  operations_ = ordinary_ =
      require_extent(checked::try_add(ordinary, finalization_),
                     "packed finalization operation capacity overflows");
  if (profile.packed_expert_authority()) {
    const auto chunks =
        require_extent(
            checked::try_add(experts.selected_rows,
                             kQuantizedVulkanMaximumPhysicalRows - 1),
            "packed expert chunk count overflows") /
        kQuantizedVulkanMaximumPhysicalRows;
    routed_ =
        require_extent(checked::try_multiply(experts.ready_groups, chunks),
                       "packed expert aggregate chunk count overflows");
    operations_ = std::max(
        operations_,
        require_extent(
            checked::try_add(routed_, finalization_),
            "packed expert finalization operation capacity overflows"));
  }
}

std::size_t transformer_shared_converted_scratch_operations(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, std::size_t maximum_batch_rows,
    std::size_t finalization_lanes, std::size_t packed_operations,
    std::size_t projection_banks) {
  if (!profile.has_packed_projection_weights())
    return packed_operations;
  const auto explicit_slots = require_extent(
      checked::try_add(
          transformer_packed_projection_scratch_operations(
              profile, projection_banks, maximum_rows, maximum_batch_rows),
          finalization_lanes),
      "Q8ACT2 finalization scratch capacity overflows");
  const bool ordered = profile.supports_ordered_evaluation(request_slots) ||
                       profile.supports_ordered_evaluation(1);
  return ordered ? explicit_slots : std::max(explicit_slots, packed_operations);
}

// Finds the largest converted-input width from the actual projection inventory,
// including externally owned routed experts; model family is not a capacity
// authority for the shared conversion scratch.
static std::size_t converted_input_width(
    const TransformerVulkanExecutionProfile &profile,
    DenseTransformerOutputDemand output_demand, bool wide_register_tiles_only) {
  std::size_t width = 0;
  const auto include = [&](const TransformerWeightParameter &weight) {
    if (!weight.is_packed())
      return;
    const auto format = weight.packed_binding().format();
    if (wide_register_tiles_only
            ? format == PackedGgufWeightFormat::Q4_K ||
                  format == PackedGgufWeightFormat::Q6_K
            : quantized_vulkan_has_int16_input(format))
      width = std::max(width, weight.logical_k());
  };
  if (output_demand == DenseTransformerOutputDemand::FullLogits)
    include(profile.global().lm_head);
  const auto include_auxiliary = [&](auto, auto, const auto &weight) { include(weight); };
  const auto ignore_binding = [](auto, auto, const auto &) {};
  const auto &qwen4 = profile.qwen4_source();
  if (qwen4)
    qwen4->visit_auxiliary_head(include_auxiliary, ignore_binding);
  for (std::size_t layer_index = 0; layer_index < profile.config().layer_count;
       ++layer_index) {
    const auto &layer = profile.layer(layer_index);
    if (layer.gated_delta) {
      for (const auto &[role, source] : layer.gated_delta->projections())
        if (source)
          include(*source);
    }
    include(layer.query_weight);
    if (layer.mla_attention && layer.mla_attention->query_ingress_weight)
      include(*layer.mla_attention->query_ingress_weight);
    include(layer.key_weight);
    if (layer.value_weight)
      include(*layer.value_weight);
    include(layer.output_weight);
    include(layer.gate_weight);
    include(layer.up_weight);
    include(layer.down_weight);
    if (qwen4)
      qwen4->visit_auxiliary_layer(layer_index, include_auxiliary, ignore_binding);
    if (wide_register_tiles_only)
      continue;
    visit_transformer_packed_expert_projections(
        profile, layer_index, [&](auto, auto, const auto &weight) {
          if constexpr (std::is_same_v<std::decay_t<decltype(weight)>,
                                       Mxfp4WeightBinding>) {
            width = std::max(width, weight.logical_k());
          } else if (weight.is_packed() &&
                     quantized_vulkan_has_int16_input(
                         weight.packed_binding().format())) {
            width = std::max(width, weight.logical_k());
          }
        });
  }
  return width;
}

std::size_t transformer_converted_input_width(
    const TransformerVulkanExecutionProfile &profile,
    DenseTransformerOutputDemand output_demand) {
  return converted_input_width(profile, output_demand, false);
}

std::size_t transformer_converted_input_slot_bytes(std::size_t rows,
                                                   std::size_t input_width) {
  const auto physical_rows =
      std::min(rows, kQuantizedVulkanMaximumPhysicalRows);
  const auto int8_bytes =
      input_width ? quantized_vulkan_int8_input_scratch_layout(physical_rows,
                                                               input_width)
                        .bytes
                  : std::size_t{0};
  const auto int16_bytes =
      input_width ? quantized_vulkan_int16_input_scratch_layout(physical_rows,
                                                                input_width)
                        .bytes
                  : std::size_t{0};
  const auto bytes = std::max(int8_bytes, int16_bytes);
  if (!bytes)
    return 0;
  const auto aligned =
      checked::try_align_up(bytes, kQuantizedVulkanResidentArenaAlignment);
  if (!aligned)
    throw std::overflow_error("Q8ACT2 scratch alignment overflows");
  return aligned.value();
}

std::size_t transformer_wide_converted_input_slot_bytes(
    std::size_t rows, std::size_t input_width) {
  return require_extent(checked::try_align_up(
      quantized_vulkan_int16_input_scratch_layout(rows, input_width).bytes,
      kQuantizedVulkanResidentArenaAlignment),
      "wide converted-input slot alignment overflows");
}

TransformerConvertedInputLayout::TransformerConvertedInputLayout(
    const TransformerVulkanExecutionProfile &profile, std::size_t rows,
    std::size_t operations, DenseTransformerOutputDemand output_demand,
    std::size_t ordered_projection_banks, bool share_wide_conversion,
    bool share_tiled_conversion)
    : operations_(operations),
      slot_bytes_(transformer_converted_input_slot_bytes(
          packed_projection_rows(profile, rows),
          transformer_converted_input_width(profile, output_demand))) {
  if (!slot_bytes_ || !operations_)
    return;
  // The queue barriers also serialize single-tile conversions. Switching
  // down to one tile must not replace the shared range with one per operation.
  serial_tiled_conversion_ = share_tiled_conversion;
  if (serial_tiled_conversion_)
    operations_ = 1;
  const auto bytes =
      require_extent(checked::try_multiply(operations_, slot_bytes_),
                     "Q8ACT2 shared scratch capacity overflows");
  if (bytes % sizeof(std::uint32_t))
    throw std::logic_error("converted input scratch is not word aligned");
  const auto elements =
      checked::try_narrow<std::int64_t>(bytes / sizeof(std::uint32_t));
  if (!elements)
    throw std::overflow_error("M19.5 shared workspace bytes overflow");
  tensor_ = TensorDesc::u32({elements.value()});
  if (rows <= kQuantizedVulkanMaximumPhysicalRows || !ordered_projection_banks)
    return;
  wide_input_width_ = converted_input_width(
      profile, DenseTransformerOutputDemand::NormalizedHiddenStates, true);
  if (!wide_input_width_)
    return;
  const auto wide_slots = share_wide_conversion
      ? std::size_t{1}
      : require_extent(
            checked::try_multiply(
                ordered_projection_banks,
                transformer_projection_stage_count(profile.config())),
            "wide converted-input stage capacity overflows");
  wide_slot_bytes_ =
      transformer_wide_converted_input_slot_bytes(rows, wide_input_width_);
  const auto wide_bytes = require_extent(
      checked::try_multiply(wide_slots, wide_slot_bytes_),
      "wide converted-input bank capacity overflows");
  const auto wide_words =
      checked::try_narrow<std::int64_t>(wide_bytes / sizeof(std::uint32_t));
  if (!wide_words)
    throw std::overflow_error("wide converted-input bank shape overflows");
  wide_tensor_ = TensorDesc::u32({wide_words.value()});
}
void TransformerConvertedInputLayout::append_device_layout(
    TensorArenaLayout &arena) const {
  if (tensor_)
    arena.append(*tensor_, kQuantizedVulkanResidentArenaAlignment);
  if (wide_tensor_)
    arena.append(*wide_tensor_, kQuantizedVulkanResidentArenaAlignment);
}
TensorHandle
TransformerConvertedInputLayout::realize(TensorArena &arena) const {
  return tensor_
             ? arena.allocate(*tensor_, kQuantizedVulkanResidentArenaAlignment,
                              "packed-converted-input")
             : TensorHandle{};
}
TensorHandle
TransformerConvertedInputLayout::realize_wide(TensorArena &arena) const {
  return wide_tensor_
             ? arena.allocate(*wide_tensor_, kQuantizedVulkanResidentArenaAlignment,
                              "wide-packed-converted-input")
             : TensorHandle{};
}
} // namespace vulformer
