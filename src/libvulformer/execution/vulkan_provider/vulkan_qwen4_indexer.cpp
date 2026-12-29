#include "execution/vulkan_provider/vulkan_qwen4_indexer.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "model_utils.hpp"
#include "shaders/qwen4_sparse_attention_summary.spv.hpp"
#include "shaders/qwen4_indexer_norm_rope.spv.hpp"
#include "shaders/qwen4_sparse_attention_reduce.spv.hpp"
#include "shaders/qwen4_sparse_indexer_0.spv.hpp"
#include "shaders/qwen4_sparse_indexer_1.spv.hpp"
#include "shaders/qwen4_sparse_indexer_2.spv.hpp"
#include "shaders/qwen4_sparse_indexer_checkpoint.spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vulformer {
namespace {

std::uint32_t shader_extent(std::size_t count, bool allow_zero = false) {
  const auto value = checked::try_narrow<std::uint32_t>(count);
  if (!value || (!allow_zero && count == 0))
    throw std::invalid_argument("Qwen 4 sparse index extent is out of range");
  return value.value();
}

struct IndexerPush {
  std::uint32_t rows, first_position, width, heads, group_size, group_budget;
  std::uint32_t complete_groups, selection_stride, source_stride, checkpoint_rows;
  vk::DeviceAddress argument_address = 0;
};
static_assert(sizeof(IndexerPush) == 48);

VulkanBufferSlice indexer_prefix(VulkanBufferSlice slice, std::size_t bytes) {
  if (slice.size_bytes < bytes)
    throw std::invalid_argument("Qwen 4 indexer operand is too small");
  slice.size_bytes = bytes;
  return slice;
}

struct Operand {
  VulkanBufferSlice slice;
  std::size_t bytes;
  bool read;
  bool write;
};

template <typename Push>
PreparedSingleGpuFloat32Dispatch prepare(
    std::span<const Operand> operands, std::span<const std::uint32_t> shader,
    VulkanKernelId id, VulkanDispatchWorkgroups groups, const Push &push,
    VulkanDeviceWorkload workload, const VulkanQwen4IndexerInvocation &invocation,
    VulkanComputePipelineVariant variant = VulkanComputePipelineVariant::Canonical) {
  if (!operands.front().slice.buffer.is_valid())
    throw std::invalid_argument("Qwen 4 sparse index requires live Vulkan storage");
  const auto runtime = operands.front().slice.buffer.runtime();
  std::vector<VulkanBufferSlice> retained;
  std::vector<VulkanInvocationOperand> addresses;
  SingleGpuFloat32DispatchObservation observation;
  for (std::size_t index = 0; index < operands.size(); ++index) {
    const auto &operand = operands[index];
    validate_vulkan_operand_slice(operand.slice, runtime->place(), operand.bytes,
                                  sizeof(std::uint32_t), "invalid Qwen 4 sparse index operand");
    for (const auto &prior : operands.first(index))
      if (((prior.write && (operand.read || operand.write)) ||
           (operand.write && (prior.read || prior.write))) &&
          prior.slice.buffer.storage_identity() == operand.slice.buffer.storage_identity() &&
          bytes::ranges_overlap(
              bytes::try_size_byte_range(prior.slice.offset_bytes, prior.bytes).value(),
              bytes::try_size_byte_range(operand.slice.offset_bytes, operand.bytes).value()))
        throw std::invalid_argument("Qwen 4 sparse index operands overlap a write");
    retained.push_back(operand.slice);
    addresses.push_back({operand.slice, sizeof(std::uint32_t), {}});
    if (operand.read) {
      observation.inputs.push_back(operand.slice);
      workload.input_bytes = checked_add(workload.input_bytes, operand.bytes);
    }
    if (operand.write) {
      observation.outputs.push_back(operand.slice);
      workload.output_bytes = checked_add(workload.output_bytes, operand.bytes);
    }
  }
  const detail::SingleGpuFloat32InternalShaderInvocation arguments{
      invocation.arguments, addresses, variant,
      shader, offsetof(Push, argument_address), invocation.invocation_root};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, shader, std::move(retained), std::as_bytes(std::span(&push, 1)),
       id, groups, invocation.correlation, workload,
       variant, std::move(observation)},
      &arguments);
}

PreparedSingleGpuFloat32Dispatch prepare(
    const VulkanQwen4IndexerLayout &layout, std::span<const Operand> operands,
    std::span<const std::uint32_t> shader, VulkanKernelId id,
    VulkanDispatchWorkgroups groups, const VulkanQwen4IndexerInvocation &invocation,
    std::uint32_t source_stride = 0, std::uint32_t checkpoint_rows = 0) {
  const IndexerPush push{
      layout.rows(), layout.first_position(), layout.head_width(), layout.heads(),
      layout.group_size(), layout.group_budget(), layout.complete_groups(),
      layout.selection_stride(), source_stride, checkpoint_rows};
  return prepare(operands, shader, id, groups, push,
                 {layout.rows(), layout.head_width(), layout.heads()}, invocation,
                 checkpoint_rows ? VulkanComputePipelineVariant::HistoryCheckpoint
                                 : VulkanComputePipelineVariant::Canonical);
}

struct TransformPush {
  std::uint32_t width, heads, source_stride, first_position, position_stride;
  std::uint32_t rotary_pairs, split_half, one_plus;
  float epsilon;
  vk::DeviceAddress argument_address = 0;
};
static_assert(sizeof(TransformPush) == 48);

struct SummaryPush {
  std::uint32_t first_position, query_heads, kv_heads, width, tokens_per_page;
  std::uint32_t page_count, key_row_words, value_row_words, kv_format;
  std::uint32_t selection_stride, group_size, group_budget, tiles;
  float scale;
  vk::DeviceAddress argument_address = 0;
};
static_assert(sizeof(SummaryPush) == 64);

struct ReducePush {
  std::uint32_t summary_offset, task_count, value_dim, summary_stride;
  std::uint32_t output_offset, sink_offset, has_sink, query_head_count;
  vk::DeviceAddress argument_address = 0;
  vk::DeviceAddress output_address = 0, sink_address = 0;
};
static_assert(sizeof(ReducePush) == 56);
constexpr std::uint32_t tile_tokens = 32;

} // namespace

VulkanQwen4IndexerLayout::VulkanQwen4IndexerLayout(
    std::size_t first, std::size_t rows, std::size_t width, std::size_t heads,
    CausalGroupSelection selection)
    : first_(shader_extent(first, true)), rows_(shader_extent(rows)),
      width_(shader_extent(width)), heads_(shader_extent(heads)),
      group_size_(shader_extent(selection.group_tokens())),
      group_budget_(shader_extent(selection.complete_group_budget())),
      complete_groups_(shader_extent(checked_add(first, rows), true) / group_size_),
      selection_stride_(shader_extent(selection.capacity())) {
  (void)shader_extent(checked_mul(checked_mul(rows, width), heads));
  (void)shader_extent(checked_mul(complete_groups_, width), true);
  (void)shader_extent(checked_mul(rows, selection_stride_));
  if (needs_scores())
    (void)shader_extent(checked_mul(rows, complete_groups_));
}

std::size_t VulkanQwen4IndexerLayout::new_groups() const noexcept {
  return complete_groups_ - first_ / group_size_;
}

std::size_t VulkanQwen4IndexerLayout::query_bytes() const noexcept {
  return input_key_bytes() * heads_;
}

std::size_t VulkanQwen4IndexerLayout::input_key_bytes() const noexcept {
  return std::size_t{rows_} * width_ * sizeof(float);
}

std::size_t VulkanQwen4IndexerLayout::pooled_key_bytes() const noexcept {
  return std::size_t{complete_groups_} * width_ * sizeof(float);
}

std::size_t VulkanQwen4IndexerLayout::score_bytes() const noexcept {
  return needs_scores() ? std::size_t{rows_} * complete_groups_ * sizeof(float) : 0;
}

std::size_t VulkanQwen4IndexerLayout::selection_bytes() const noexcept {
  return std::size_t{rows_} * selection_stride_ * sizeof(std::uint32_t);
}

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_pool(
    const VulkanQwen4IndexerLayout &layout, const VulkanBufferSlice &projected_keys,
    const VulkanBufferSlice &tail, const VulkanBufferSlice &new_pooled_keys,
    const VulkanQwen4IndexerInvocation &invocation, std::size_t input_row_stride,
    const VulkanBufferSlice &prefix_checkpoints) {
  const auto width = layout.head_width();
  const auto stride = input_row_stride ? input_row_stride : width;
  if (stride < width)
    throw std::invalid_argument("Qwen 4 key projection stride is smaller than its head");
  const auto input_elements = shader_extent(checked_add(checked_mul(layout.rows() - 1, stride), width));
  const auto input_bytes = checked_mul(input_elements, sizeof(float));
  const auto key_bytes = checked_mul(width, sizeof(float));
  const bool checkpoint = prefix_checkpoints.buffer.is_valid();
  const auto checkpoint_rows = checkpoint ? prefix_checkpoints.size_bytes / key_bytes : 0;
  if (checkpoint && (!checkpoint_rows || checkpoint_rows > layout.rows() ||
                     prefix_checkpoints.size_bytes % key_bytes))
    throw std::invalid_argument("Qwen 4 index checkpoints do not match the current rows");
  const auto groups = layout.new_groups();
  const std::array operands{
      Operand{indexer_prefix(projected_keys, input_bytes), input_bytes, true, false},
      Operand{tail, key_bytes, layout.first_position() % layout.group_size() != 0, true},
      Operand{groups ? new_pooled_keys : tail, groups ? groups * key_bytes : key_bytes,
              false, groups != 0},
      Operand{prefix_checkpoints, prefix_checkpoints.size_bytes, false, checkpoint}};
  return prepare(layout, std::span(operands).first(checkpoint ? 4 : groups ? 3 : 2),
                 checkpoint ? std::span<const std::uint32_t>(kQwen4SparseIndexerCheckpointSpv)
                            : std::span<const std::uint32_t>(kQwen4SparseIndexer0Spv),
                 VulkanKernelId::Float32Qwen4PoolKeys,
                 {checked::try_ceil_div(layout.head_width(), 64U).value(), 1, 1},
                 invocation, shader_extent(stride), shader_extent(checkpoint_rows, true));
}

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_transform(
    const VulkanQwen4IndexerLayout &layout, bool pooled_keys,
    const VulkanQwen4IndexerTransform &transform,
    const VulkanQwen4IndexerInvocation &invocation) {
  const auto rows = pooled_keys ? layout.new_groups() : layout.rows();
  const auto heads = pooled_keys ? 1u : layout.heads();
  const auto width = layout.head_width();
  const auto packed_row = checked_mul(heads, width);
  const auto stride = transform.input_row_stride ? transform.input_row_stride : packed_row;
  const auto position_stride = pooled_keys ? layout.group_size() : 1u;
  const auto first = pooled_keys ? layout.first_position() / position_stride * position_stride
                                 : layout.first_position();
  if (!rows || stride < packed_row || !std::isfinite(transform.epsilon) ||
      transform.epsilon <= 0.0F || transform.rotary_dimensions > width ||
      transform.rotary_dimensions % 2)
    throw std::invalid_argument("invalid Qwen 4 indexer normalization or rotary geometry");
  const auto pairs = transform.rotary_dimensions / 2;
  const auto extent = [](std::size_t words) {
    return checked_mul(shader_extent(words, true), sizeof(float));
  };
  const auto source = extent(checked_add(checked_mul(rows - 1, stride), packed_row));
  const auto output = extent(checked_mul(rows, packed_row));
  const auto rotary_rows = checked_add(first, checked_add(1, checked_mul(rows - 1, position_stride)));
  const auto rotary_bytes = extent(checked_mul(rotary_rows, pairs));
  const TransformPush push{
      width, heads, shader_extent(stride), first, position_stride,
      shader_extent(pairs, true), transform.split_half ? 1u : 0u,
      transform.weight_kind == RmsNormWeightKind::OnePlusWeight ? 1u : 0u,
      transform.epsilon};
  const std::array operands{
      Operand{indexer_prefix(transform.input, source), source, true, false},
      Operand{transform.weights, extent(width), true, false},
      Operand{indexer_prefix(transform.output, output), output, false, true},
      Operand{indexer_prefix(transform.cosines, rotary_bytes), rotary_bytes, true, false},
      Operand{indexer_prefix(transform.sines, rotary_bytes), rotary_bytes, true, false}};
  return prepare(std::span(operands).first(pairs ? 5 : 3),
                 kQwen4IndexerNormRopeSpv, VulkanKernelId::Float32Qwen4IndexerTransform,
                 {shader_extent(checked_mul(rows, heads)), 1, 1}, push,
                 {rows, width, heads}, invocation);
}

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_scores(
    const VulkanQwen4IndexerLayout &layout, const VulkanBufferSlice &query,
    const VulkanBufferSlice &pooled_keys, const VulkanBufferSlice &scores,
    const VulkanQwen4IndexerInvocation &invocation) {
  if (!layout.needs_scores())
    throw std::invalid_argument("Qwen 4 sparse index has no score work");
  const std::array operands{
      Operand{query, layout.query_bytes(), true, false},
      Operand{pooled_keys, layout.pooled_key_bytes(), true, false},
      Operand{scores, layout.score_bytes(), false, true}};
  // Tile group IDs across X and Z to cover contexts longer than one
  // portable Vulkan workgroup-count dimension.
  constexpr std::uint32_t min_workgroup_count = 65535;
  const auto groups_x = std::min(layout.complete_groups(), min_workgroup_count);
  const auto groups_z = checked::try_ceil_div(layout.complete_groups(), groups_x).value();
  return prepare(layout, operands, kQwen4SparseIndexer1Spv,
                 VulkanKernelId::Float32Qwen4ScoreGroups,
                 {groups_x, layout.rows(), groups_z}, invocation);
}

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_selection(
    const VulkanQwen4IndexerLayout &layout, const VulkanBufferSlice &scores,
    const VulkanBufferSlice &selection, const VulkanQwen4IndexerInvocation &invocation) {
  const std::array operands{
      Operand{selection, layout.selection_bytes(), false, true},
      Operand{scores, layout.score_bytes(), true, false}};
  return prepare(layout, std::span(operands).first(layout.needs_scores() ? 2 : 1),
                 kQwen4SparseIndexer2Spv, VulkanKernelId::Uint32Qwen4SelectTokens,
                 {layout.rows(), 1, 1}, invocation);
}

VulkanQwen4SparseAttentionLayout::VulkanQwen4SparseAttentionLayout(
    const VulkanQwen4IndexerLayout &indexer, std::size_t query_heads,
    std::size_t kv_heads, std::size_t width)
    : indexer_(indexer), query_heads_(shader_extent(query_heads)),
      kv_heads_(shader_extent(kv_heads)), width_(shader_extent(width)),
      tiles_(0), query_rows_(shader_extent(checked_mul(indexer.rows(), query_heads))) {
  if (query_heads_ % kv_heads_)
    throw std::invalid_argument("Qwen 4 sparse attention head grouping is invalid");
  const CausalGroupSelection selection(
      indexer.group_size(), checked_mul(indexer.group_size(), indexer.group_budget()));
  std::size_t widest = 0;
  for (std::size_t row = 1; row <= indexer.rows(); ++row)
    widest = std::max(widest, selection.token_count(indexer.first_position() + row));
  tiles_ = checked::try_ceil_div(shader_extent(widest), tile_tokens).value();
  (void)shader_extent(checked_mul(query_rows_, width_));
  (void)shader_extent(checked_mul(query_rows_, checked_mul(tiles_, checked_add(width_, 2))));
}

std::size_t VulkanQwen4SparseAttentionLayout::activation_bytes() const noexcept {
  return std::size_t{query_rows_} * width_ * sizeof(float);
}

std::size_t VulkanQwen4SparseAttentionLayout::summary_bytes() const noexcept {
  return std::size_t{query_rows_} * tiles_ * (width_ + 2) * sizeof(float);
}

VulkanQwen4SparseKvBinding bind_vulkan_qwen4_sparse_kv(
    const RequestPagedKvLayerAuthorization &authorization,
    const VulkanKvRequestReservation &reservation, const VulkanBufferSlice &page_table) {
  if ((!authorization.live_for_preparation() && !authorization.candidate_published()) ||
      !authorization.binds_reservation(reservation) || authorization.reads_prefix_only() ||
      authorization.candidate_end() <= 0)
    throw std::invalid_argument("Qwen 4 sparse attention requires its exact GPU KV reader");
  const auto &config = reservation.config();
  const auto layer = authorization.layer();
  if (config.backing_for_layer(layer) != KvPageBackingKind::GpuMemory ||
      config.block_format != config.value_block_format())
    throw std::invalid_argument("Qwen 4 sparse attention KV planes use incompatible storage");
  const auto end = static_cast<std::size_t>(authorization.candidate_end());
  const auto page_tokens = static_cast<std::size_t>(config.tokens_per_page);
  const auto pages = checked::try_ceil_div(end, page_tokens).value();
  const auto token_layout = config.token_layout(layer);
  const auto row = token_layout.prefix(1);
  const auto page_bytes = token_layout.prefix(page_tokens);
  const auto table_bytes = checked_mul(pages, 2 * sizeof(vk::DeviceAddress));
  if (page_table.size_bytes < table_bytes ||
      page_table.offset_bytes % alignof(vk::DeviceAddress))
    throw std::invalid_argument("invalid Qwen 4 KV page table");
  auto table = page_table;
  table.size_bytes = table_bytes;
  validate_invocation_argument_root(table, reservation.runtime());
  const auto runs = reservation.published_layer(layer).pin_prefix(pages);
  VulkanQwen4SparseKvBinding binding{
      {table, pages, page_tokens, row.keys, row.values, config.block_format}, {}};
  std::vector<VulkanBufferSlice> addresses;
  addresses.reserve(checked_mul(pages, std::size_t{2}));
  binding.page_pins.reserve(runs.size());
  for (const auto &run : runs) {
    const auto &page = *run.first;
    const auto &block = *page.block;
    const auto plane = [&](const VulkanDeviceBuffer &buffer, std::size_t start,
                           std::size_t stride, std::size_t bytes,
                           std::size_t page_offset) {
      const auto offset = checked_add(start, checked_mul(page_offset, stride));
      const VulkanBufferSlice result{buffer.place(), buffer, offset, bytes};
      validate_vulkan_operand_slice(result, page_table.place, bytes, sizeof(std::uint32_t),
                                    "invalid Qwen 4 KV page operand");
      return result;
    };
    for (int index = 0; index < run.references; ++index) {
      addresses.push_back(plane(block.keys, page.key_offset_bytes,
                                block.key_page_stride_bytes, page_bytes.keys, index));
      addresses.push_back(plane(block.values, page.value_offset_bytes,
                                block.value_page_stride_bytes, page_bytes.values, index));
    }
    binding.page_pins.push_back(run.first);
  }
  write_invocation_device_addresses(table, addresses);
  return binding;
}

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_attention_summary(
    const VulkanQwen4SparseAttentionLayout &layout,
    const VulkanQwen4SparseKvView &kv, const VulkanBufferSlice &query,
    const VulkanBufferSlice &selection, const VulkanBufferSlice &summary,
    const VulkanQwen4IndexerInvocation &invocation, std::optional<float> score_scale) {
  const auto &indexer = layout.indexer();
  const auto scale = score_scale.value_or(1.0F / std::sqrt(static_cast<float>(layout.width())));
  if (!std::isfinite(scale))
    throw std::invalid_argument("Qwen 4 sparse attention score scale is invalid");
  const auto page_tokens = shader_extent(kv.tokens_per_page);
  const auto page_count = shader_extent(kv.page_count);
  const auto reached = checked_add(indexer.first_position(), indexer.rows());
  if (checked::try_ceil_div(reached, std::size_t{page_tokens}).value() > page_count ||
      kv.key_row_bytes % sizeof(std::uint32_t) ||
      kv.value_row_bytes % sizeof(std::uint32_t))
    throw std::invalid_argument("Qwen 4 sparse attention page geometry is invalid");
  const auto head_bytes = kv.format
      ? checked_mul(checked::try_ceil_div(layout.width(), 32U).value(),
                    kv_block_payload_bytes(*kv.format))
      : checked_mul(layout.width(), sizeof(float));
  const auto min_row_bytes = checked_mul(layout.kv_heads(), head_bytes);
  if (kv.key_row_bytes < min_row_bytes || kv.value_row_bytes < min_row_bytes)
    throw std::invalid_argument("Qwen 4 sparse attention KV rows are too small");
  (void)shader_extent(checked_mul(page_tokens, kv.key_row_bytes / sizeof(std::uint32_t)));
  (void)shader_extent(checked_mul(page_tokens, kv.value_row_bytes / sizeof(std::uint32_t)));
  const SummaryPush push{
      indexer.first_position(), layout.query_heads(), layout.kv_heads(), layout.width(),
      page_tokens, page_count, shader_extent(kv.key_row_bytes / sizeof(std::uint32_t)),
      shader_extent(kv.value_row_bytes / sizeof(std::uint32_t)),
      kv.format ? static_cast<std::uint32_t>(*kv.format) : 0,
      indexer.selection_stride(), indexer.group_size(), indexer.group_budget(), layout.tiles(),
      scale};
  const std::array operands{
      Operand{query, layout.activation_bytes(), true, false},
      Operand{selection, indexer.selection_bytes(), true, false},
      Operand{kv.page_table, checked_mul(page_count, 2 * sizeof(vk::DeviceAddress)), true, false},
      Operand{summary, layout.summary_bytes(), false, true}};
  return prepare(operands, kQwen4SparseAttentionSummarySpv, VulkanKernelId::Float32Qwen4SparseAttention,
                 {layout.query_heads(), indexer.rows(), layout.tiles()}, push,
                 {indexer.rows(), layout.width(), layout.query_heads()}, invocation);
}

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_attention_reduction(
    const VulkanQwen4SparseAttentionLayout &layout, const VulkanBufferSlice &summary,
    const VulkanBufferSlice &output, const VulkanQwen4IndexerInvocation &invocation) {
  const ReducePush push{0, layout.tiles(), layout.width(), layout.width() + 2, 0,
                        0, 0, layout.query_rows()};
  const std::array operands{
      Operand{summary, layout.summary_bytes(), true, false},
      Operand{output, layout.activation_bytes(), false, true}};
  return prepare(operands, kQwen4SparseAttentionReduceSpv,
                 VulkanKernelId::PagedKvReductionFloat32,
                 {layout.query_rows(), 1, 1}, push,
                 {layout.indexer().rows(), layout.width(), layout.query_heads()}, invocation);
}

} // namespace vulformer
#endif
