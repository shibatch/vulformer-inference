#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/physical_operation/retained_input_reservation.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "execution/vulkan_provider/quantized_vulkan_gemm.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "tensor_slice_lowering.hpp"
#include "transformer_cohort_row_plan.hpp"
#include "transformer_decode_workspace.hpp"
#include "vulkan_runtime.hpp"
#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
constexpr auto kDecodeTokenUsage = vk::BufferUsageFlagBits::eStorageBuffer |
                                  vk::BufferUsageFlagBits::eTransferDst;
constexpr auto kDecodeMappedUsage = vk::BufferUsageFlagBits::eStorageBuffer;
constexpr auto kDecodeMappedProperties =
    vk::MemoryPropertyFlagBits::eHostVisible |
    vk::MemoryPropertyFlagBits::eHostCoherent;
const TransformerDecodeWorkspacePlan &require_decode_workspace_plan(
    const std::shared_ptr<const TransformerDecodeWorkspacePlan> &plan) {
  if (!plan)
    throw std::invalid_argument("decode workspace plan is absent");
  return *plan;
}
// Coherent parameter and token buffers retain persistent mapping across replay.
TensorHandle allocate_mapped(VulkanRuntime &runtime, const TensorDesc &desc,
                             vk::BufferUsageFlags usage = kDecodeMappedUsage) {
  return TensorHandle(
      desc,
      TensorStorage::serving_storage(runtime, TensorMemoryKind::GpuHostVisible,
                                     desc.byte_size, usage, kDecodeMappedProperties,
                                     VulkanBufferMappingMode::Persistent),
      0, desc.byte_size);
}
bool covers_mapped_frame(const TensorHandle *previous,
                         const CompiledProgramTensorRequirement &requirement) {
  return previous && previous->is_valid() &&
         previous->memory_kind() == requirement.memory &&
         previous->accessible_size_bytes() >= requirement.allocation.byte_size;
}

bool covers_embedding_tokens(const TensorHandle *previous, const VulkanRuntime &runtime,
                             std::size_t bytes) {
  return previous && previous->is_valid() && !previous->offset_bytes() &&
         previous->memory_kind() == TensorMemoryKind::GpuHostVisible &&
         previous->storage()->vulkan_buffer().runtime().get() == &runtime &&
         previous->storage()->capacity_bytes() >= bytes &&
         (previous->storage()->vulkan_buffer().usage() & kDecodeTokenUsage) == kDecodeTokenUsage;
}
} // namespace

// Resolve a typed alias from the same schema used by capacity planning.
// The caller's existing parameter lease owns publication and final-reader life.
TensorHandle TransformerDecodeWorkspacePlan::compiled_rotary_sequence_ends(
    const TensorHandle &parameters, std::size_t metadata_layers,
    std::size_t rotary_words_per_row) {
  const auto &desc = parameters.desc();
  if (desc.dtype != TensorDType::UInt32 || desc.shape.size() != 2 ||
      desc.shape[0] <= 0 || desc.shape[1] <= 0 || !rotary_words_per_row)
    throw std::invalid_argument("compiled rotary sequence tail is absent");
  const auto rows = static_cast<std::size_t>(desc.shape[0]);
  const auto width = SingleGpuCompiledDecodeAttention::parameter_row_words(
      metadata_layers, rotary_words_per_row);
  const auto prefix =
      SingleGpuCompiledDecodeAttention::parameter_metadata_prefix_words(
          rows, metadata_layers);
  const auto tail = checked::try_multiply(rows, rotary_words_per_row);
  if (!width || !prefix || !tail ||
      static_cast<std::size_t>(desc.shape[1]) != width.value())
    throw std::invalid_argument(
        "compiled rotary sequence tail geometry differs from plan");
  const auto extent = checked::try_narrow<std::int64_t>(tail.value());
  const auto offset =
      checked::try_multiply(prefix.value(), sizeof(std::uint32_t));
  const auto bytes = checked::try_multiply(tail.value(), sizeof(std::uint32_t));
  const auto base =
      offset ? checked::try_add(parameters.offset_bytes(), offset.value())
             : checked::Result<std::size_t>::failure();
  if (!extent || !base || !bytes)
    throw std::overflow_error(
        "compiled rotary sequence tail exceeds its range");
  return TensorHandle(TensorDesc::u32({extent.value()}), parameters.storage(),
                      base.value(), bytes.value());
}

// O(rows) mapped stores under the caller's existing exclusive parameter lease;
// no allocation, synchronization or completion observation is introduced.
void TransformerDecodeWorkspacePlan::publish_compiled_rotary_sequence_end(
    const TensorHandle &parameters, std::size_t metadata_layers,
    std::size_t row_begin, std::size_t rows, std::size_t step_end,
    std::size_t rotary_words_per_row) {
  const auto ends = compiled_rotary_sequence_ends(parameters, metadata_layers,
                                                  rotary_words_per_row);
  const auto end = checked::try_narrow<std::uint32_t>(step_end);
  if (!rows || !end || row_begin > ends.desc().element_count ||
      rows > ends.desc().element_count - row_begin)
    throw std::invalid_argument(
        "compiled rotary step exceeds its charged tail");
  auto *mapped = ends.storage()->vulkan_mapped_data();
  if (!mapped)
    throw std::invalid_argument(
        "compiled rotary step parameters are not mapped");
  auto *words = reinterpret_cast<std::uint32_t *>(mapped + ends.offset_bytes());
  std::fill_n(words + row_begin, rows, end.value());
}

// The selected projection owner consumes this exact leased extent, subdividing
// packed tiles when needed. Never expose another program through the envelope.
VulkanBufferSlice TransformerDecodeWorkspacePlan::epilogue_argument_storage(
    const TransformerDecodeWorkspace &workspace) {
  return tensor_handle_to_vulkan_buffer_range(workspace.epilogue_arguments);
}

// Expose only the current row lease, never an independently mutable backing.
VulkanBufferSlice TransformerDecodeWorkspacePlan::embedding_argument_storage(
    const TransformerDecodeWorkspace &workspace) {
  return tensor_handle_to_vulkan_buffer_range(workspace.embedding_arguments_);
}

// A prefix records all selected gathers before submission. The first row's
// distinct role frames stay immutable through their covering completion.
VulkanBufferSlice TransformerDecodeWorkspacePlan::embedding_argument_frame(
    const TransformerDecodeWorkspace &workspace, EmbeddingArgumentRole role) {
  const auto &shape = workspace.embedding_arguments_.desc().shape;
  const auto stride =
      TransformerDecodeWorkspaceLayout::norm_argument_stride_bytes();
  const auto words = stride / sizeof(std::uint32_t);
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      static_cast<std::size_t>(shape[1]) % words)
    throw std::invalid_argument("invalid decode embedding argument shape");
  const auto index = static_cast<std::size_t>(role);
  if (index >= static_cast<std::size_t>(shape[1]) / words)
    throw std::invalid_argument(
        "decode embedding argument role is not selected");
  auto result = embedding_argument_storage(workspace);
  result.offset_bytes += index * stride;
  result.size_bytes = SingleGpuFloat32TokenEmbeddingGatherSpec::argument_bytes;
  return result;
}

// This is one invocation's mapped row lease, never a retained cache entry's
// private workspace. The ordinary norm provider owns its selected frame ABI.
VulkanBufferSlice TransformerDecodeWorkspacePlan::final_norm_argument_storage(
    const TransformerDecodeWorkspace &workspace) {
  return tensor_handle_to_vulkan_buffer_range(workspace.final_norm_arguments);
}

VulkanBufferSlice
TransformerDecodeWorkspacePlan::final_softcap_argument_storage(
    const TransformerDecodeWorkspace &workspace) {
  return tensor_handle_to_vulkan_buffer_range(
      workspace.final_softcap_arguments);
}

VulkanBufferSlice TransformerDecodeWorkspacePlan::argmax_argument_storage(
    const TransformerDecodeWorkspace &workspace) {
  return tensor_handle_to_vulkan_buffer_range(workspace.argmax_arguments);
}

// All physical tiles for this selected role fit in its useful-row interval.
// Commands retain the current view, while immutable region metadata owns no
// workspace lease. Neighboring roles/layers/programs remain inaccessible.
VulkanBufferSlice TransformerDecodeWorkspacePlan::layer_argument_storage(
    const TransformerDecodeWorkspace &workspace, std::size_t layer,
    LayerArgumentRole role, std::size_t rows) const {
  return layer_argument_storage(workspace, layer_argument_region(layer, role),
                                rows);
}

// Both aggregate and physical-frame views consume this one checked layout.
VulkanBufferSlice TransformerDecodeWorkspacePlan::layer_argument_storage(
    const TransformerDecodeWorkspace &workspace,
    const LayerArgumentRegion &region, std::size_t rows) const {
  const auto &tensor = workspace.layer_arguments;
  const auto &shape = tensor.desc().shape;
  const auto extent = checked::try_multiply(rows, layer_argument_row_bytes_);
  const auto offset = checked::try_multiply(rows, region.row_offset);
  const auto bytes = checked::try_multiply(rows, region.row_stride);
  if (!rows || shape.size() != 2 || shape[1] <= 0 ||
      static_cast<std::size_t>(shape[1]) !=
          layer_argument_row_bytes_ / sizeof(std::uint32_t) ||
      !extent || extent.value() > tensor.desc().byte_size || !offset ||
      !bytes || offset.value() > extent.value() ||
      bytes.value() > extent.value() - offset.value())
    throw std::invalid_argument("decode layer arguments exceed their lease");
  auto slice = tensor_handle_to_vulkan_buffer_range(tensor);
  slice.offset_bytes += offset.value();
  slice.size_bytes = bytes.value();
  return slice;
}

// Recorded per-member stages cannot overwrite another stage's mapped frame.
// Positive aligned strides and the checked aggregate envelope bound the
// multiplication/addition below without another allocation or range owner.
VulkanBufferSlice TransformerDecodeWorkspacePlan::layer_argument_frame(
    const TransformerDecodeWorkspace &workspace, std::size_t layer,
    LayerArgumentRole role, std::size_t rows, std::size_t frame) const {
  const auto &region = layer_argument_region(layer, role);
  auto slice = layer_argument_storage(workspace, region, rows);
  if (frame >= rows)
    throw std::invalid_argument(
        "decode layer argument frame is outside its lease");
  slice.offset_bytes += frame * region.row_stride;
  slice.size_bytes = region.row_stride;
  return slice;
}

// A program's layer layout is immutable metadata in its leased row shape.
// Expose only this layer's ABI frame, never another layer or row's arguments.
VulkanBufferSlice
TransformerDecodeWorkspacePlan::layer_input_norm_argument_slice(
    const TransformerDecodeWorkspace &workspace, std::size_t layer) {
  const auto &tensor = workspace.layer_input_norm_arguments;
  const auto &shape = tensor.desc().shape;
  const auto stride =
      TransformerDecodeWorkspaceLayout::norm_argument_stride_bytes();
  if (shape.size() != 2 || shape[1] <= 0)
    throw std::invalid_argument("invalid decode layer norm argument shape");
  const auto row_bytes = checked::try_multiply(
      static_cast<std::size_t>(shape[1]), sizeof(std::uint32_t));
  if (!row_bytes || row_bytes.value() % stride ||
      layer >= row_bytes.value() / stride)
    throw std::invalid_argument("invalid decode layer norm argument layer");
  auto slice = tensor_handle_to_vulkan_buffer_range(tensor);
  const auto offset = checked::try_multiply(layer, stride);
  if (!offset || offset.value() > slice.size_bytes ||
      SingleGpuFloat32RmsNormSpec::argument_bytes >
          slice.size_bytes - offset.value())
    throw std::invalid_argument("decode layer norm frame exceeds its lease");
  // Bounds above and the validated tensor handle prove the absolute sum fits.
  slice.offset_bytes += offset.value();
  slice.size_bytes = SingleGpuFloat32RmsNormSpec::argument_bytes;
  return slice;
}

VulkanBufferSlice TransformerDecodeWorkspacePlan::ingress_argument_slice(
    const TransformerDecodeWorkspace &workspace, std::size_t member) {
  auto slice =
      tensor_handle_to_vulkan_buffer_range(workspace.ingress_arguments);
  // Member geometry stays inside the exact current row lease.
  const auto bytes = slice.size_bytes;
  const auto offset = checked::try_multiply(
      member, kQuantizedVulkanResidentArenaAlignment);
  if (!offset || offset.value() > bytes ||
      SingleGpuFloat32TokenEmbeddingGatherSpec::argument_bytes >
          bytes - offset.value())
    throw std::invalid_argument("compiled ingress argument member is absent");
  slice.offset_bytes += offset.value();
  slice.size_bytes = SingleGpuFloat32TokenEmbeddingGatherSpec::argument_bytes;
  return slice;
}

std::size_t TransformerDecodeWorkspacePlan::selected_device_heap_mapped_bytes(
    const VulkanRuntime &runtime, TransformerDecodeWorkspace *mapped_source,
    const TensorHandle *embedding_source, std::vector<std::size_t> *ranges) const {
  if (!graph_count_)
    return 0;
  std::size_t total = 0;
  const auto add = [&](const auto &tensor, vk::BufferUsageFlags usage) {
    if (ranges) {
      ranges->push_back(tensor.allocation.byte_size);
      return;
    }
    const auto requirement = runtime.buffer_allocation_requirement(
        tensor.allocation.byte_size, usage, kDecodeMappedProperties);
    if (requirement.heap_index != runtime.selected_device_local_heap_index())
      return;
    const auto bytes = checked::try_narrow<std::size_t>(requirement.bytes);
    if (!bytes)
      throw std::overflow_error("decode mapped heap charge overflows");
    const auto next = checked::try_add(total, bytes.value());
    if (!next)
      throw std::overflow_error("decode mapped heap charge overflows");
    total = next.value();
  };
  if (!covers_embedding_tokens(embedding_source, runtime, embedding_tokens_.allocation.byte_size))
    add(embedding_tokens_, kDecodeTokenUsage);
  for (const auto &resource : graph_resources_) {
    const auto &tensor = resource.requirement;
    if (tensor.memory == TensorMemoryKind::GpuHostVisible &&
        !covers_mapped_frame(mapped_source ? &resource.destination(*mapped_source) : nullptr, tensor))
      add(tensor, kDecodeMappedUsage);
  }
  return total;
}

TransformerDecodeWorkspace
TransformerDecodeWorkspacePlan::allocate_pool(TensorArena &arena,
                                              VulkanRuntime &runtime,
                                              TransformerDecodeWorkspace *mapped_source) const {
  if (!graph_count_)
    throw std::logic_error("decode workspace is not selected");
  TransformerDecodeWorkspace result;
  for (const auto &resource : graph_resources_) {
    const auto &req = resource.requirement;
    auto &tensor = resource.destination(result);
    if (req.memory == TensorMemoryKind::GpuDeviceLocal) {
      tensor = arena.allocate(req.allocation, req.alignment_bytes, req.label);
    } else {
      // Argument frames are populated for each submission. Under the exclusive
      // gate a covering mapped buffer needs only a view with the new geometry.
      const auto *old = mapped_source ? &resource.destination(*mapped_source) : nullptr;
      if (covers_mapped_frame(old, req)) {
        // The descriptor narrows the active frame. Preserve exactly the
        // original lease extent so a later expansion can reuse it.
        tensor = TensorHandle(req.allocation, old->storage(), old->offset_bytes(),
                              old->accessible_size_bytes());
      } else {
        tensor = allocate_mapped(runtime, req.allocation);
      }
    }
  }
  return result;
}

TensorHandle
TransformerDecodeWorkspacePlan::allocate_embedding(TensorArena &arena) const {
  if (!graph_count_)
    return {};
  return arena.allocate(embedding_.allocation, embedding_.alignment_bytes,
                        embedding_.label);
}

TensorHandle TransformerDecodeWorkspacePlan::allocate_embedding_tokens(
    VulkanRuntime &runtime, const TensorHandle *previous) const {
  if (!graph_count_)
    return {};
  if (covers_embedding_tokens(previous, runtime, embedding_tokens_.allocation.byte_size))
    return TensorHandle(embedding_token_view_, previous->storage(), 0,
                        embedding_token_view_.byte_size);
  auto backing = allocate_mapped(runtime, embedding_tokens_.allocation, kDecodeTokenUsage);
  return TensorHandle(embedding_token_view_, backing.storage(), 0,
                      embedding_token_view_.byte_size);
}

// Each independently retained cold cohort starts at a stable request slot.
// Its first slot supplies one frame; no logical token or other slot is exposed.
VulkanBufferSlice TransformerDecodeWorkspacePlan::cold_embedding_argument_frame(
    const TensorHandle &tokens, std::size_t request_slot) const {
  if (request_slot >= embedding_request_capacity_ ||
      tokens.desc().dtype != TensorDType::UInt32 ||
      tokens.desc().byte_size != embedding_token_view_.byte_size)
    throw std::invalid_argument("invalid cold embedding token argument view");
  auto result = tensor_handle_to_vulkan_buffer_range(tokens);
  const auto offset =
      cold_embedding_arguments_offset_ +
      request_slot *
          TransformerDecodeWorkspaceLayout::norm_argument_stride_bytes();
  if (offset > result.buffer.size() - result.offset_bytes ||
      SingleGpuFloat32TokenEmbeddingGatherSpec::argument_bytes >
          result.buffer.size() - result.offset_bytes - offset)
    throw std::invalid_argument("cold embedding arguments exceed backing");
  result.offset_bytes += offset;
  result.size_bytes = SingleGpuFloat32TokenEmbeddingGatherSpec::argument_bytes;
  return result;
}
// Vulkan backing uses the common slot, claim and loan owners.
TransformerDecodeWorkspacePool::TransformerDecodeWorkspacePool(
    std::shared_ptr<const TransformerDecodeWorkspacePlan> plan,
    TensorArena &arena, VulkanRuntime &runtime,
    TransformerDecodeWorkspacePool *mapped_source)
    : plan_(std::move(plan)),
      tensors_(require_decode_workspace_plan(plan_).allocate_pool(
          arena, runtime, mapped_source ? &mapped_source->tensors_ : nullptr)),
      inventory_(plan_->request_capacity_, plan_->maximum_rows_per_request_) {}

std::size_t TransformerDecodeWorkspacePool::mapped_replacement_heap_bytes(
    const TransformerDecodeWorkspacePlan &replacement, const VulkanRuntime &runtime,
    const TensorHandle &embedding_tokens, std::vector<std::size_t> *ranges) {
  return replacement.selected_device_heap_mapped_bytes(runtime, &tensors_, &embedding_tokens, ranges);
}

TransformerDecodeWorkspacePool *TransformerDecodeWorkspacePool::segment_at(
    std::size_t first) noexcept {
  if (!first)
    return this;
  const auto it = std::ranges::lower_bound(segments_, first, {}, &Segment::first);
  return it != segments_.end() && it->first == first ? it->storage.get() : nullptr;
}

TransformerDecodeWorkspacePool::~TransformerDecodeWorkspacePool() = default;

std::size_t TransformerDecodeWorkspacePool::prepare_segment_append(
    const TransformerDecodeWorkspacePool &segment) {
  if (!segment.segments_.empty() || !segment.inventory_.unused())
    throw std::invalid_argument("decode workspace segment is not unused");
  const auto &other = *segment.plan_;
  const auto compatible_resource = [&](const auto &left, const auto &right) {
    return left.destination == right.destination &&
           left.per_token_row == right.per_token_row &&
           left.reserved_row_bytes == right.reserved_row_bytes &&
           left.requirement.memory == right.requirement.memory &&
           left.desc.dtype == right.desc.dtype &&
           left.desc.shape.size() == right.desc.shape.size() &&
           left.desc.element_count / plan_->request_capacity_ ==
               right.desc.element_count / other.request_capacity_ &&
           (left.desc.shape.size() != 2 ||
            left.desc.shape[1] == right.desc.shape[1]);
  };
  const auto compatible_region = [](const auto &left, const auto &right) {
    return left.layer == right.layer && left.role == right.role &&
           left.row_offset == right.row_offset &&
           left.row_stride == right.row_stride;
  };
  if (other.maximum_rows_per_request_ != plan_->maximum_rows_per_request_ ||
      !std::equal(plan_->graph_resources_.begin(),
                  plan_->graph_resources_.end(), other.graph_resources_.begin(),
                  other.graph_resources_.end(), compatible_resource) ||
      !std::equal(plan_->layer_argument_regions_.begin(),
                  plan_->layer_argument_regions_.end(),
                  other.layer_argument_regions_.begin(),
                  other.layer_argument_regions_.end(), compatible_region))
    throw std::invalid_argument("decode workspace segment layout differs");
  const auto end = inventory_.prepare_segment_append(segment.inventory_);
  segments_.reserve(segments_.size() + 1);
  return end;
}

void TransformerDecodeWorkspacePool::append_segment(
    std::unique_ptr<TransformerDecodeWorkspacePool> &&segment) {
  if (!segment)
    throw std::invalid_argument("decode workspace segment is not unused");
  (void)prepare_segment_append(*segment);
  const auto first = program_capacity();
  inventory_.append_segment(segment->inventory_);
  segments_.push_back({first, std::move(segment)});
}

bool TransformerDecodeWorkspacePool::can_remove_last_segment() const noexcept {
  return !segments_.empty() && inventory_.can_remove_last_segment();
}

std::unique_ptr<TransformerDecodeWorkspacePool>
TransformerDecodeWorkspacePool::remove_last_segment() {
  if (!can_remove_last_segment())
    throw std::logic_error("decode workspace tail still owns capacity");
  inventory_.remove_last_segment();
  auto result = std::move(segments_.back().storage);
  segments_.pop_back();
  return result;
}

bool TransformerDecodeWorkspacePool::can_acquire(
    std::size_t first, std::size_t count, std::size_t rows_per_request) const {
  return inventory_.can_acquire(first, count, rows_per_request);
}

std::optional<TransformerDecodeWorkspacePool::Lease>
TransformerDecodeWorkspacePool::try_acquire(std::size_t first,
                                            std::size_t count,
                                            std::size_t rows_per_request) {
  TransformerDecodeWorkspace views;
  auto slots = inventory_.try_acquire(
      first, count, rows_per_request, [&](std::size_t selected) {
        views = make_view(selected, count * rows_per_request, count);
      });
  if (!slots)
    return std::nullopt;
  return Lease(*this, std::move(*slots), rows_per_request, std::move(views));
}

TransformerDecodeWorkspace TransformerDecodeWorkspacePool::make_view(
    std::size_t first, std::size_t token_rows, std::size_t members) {
  for (auto segment = segments_.rbegin(); segment != segments_.rend();
       ++segment)
    if (first >= segment->first)
      return segment->storage->make_view(first - segment->first, token_rows,
                                         members);
  return plan_->graph_view(tensors_, first, token_rows, members);
}

std::optional<TransformerDecodeWorkspacePool::Lease>
TransformerDecodeWorkspacePool::try_acquire_contiguous(
    std::size_t count, std::size_t rows_per_request, LayerClaim *credit) {
  if (credit && credit->owner_ != this)
    throw std::invalid_argument("workspace loan belongs to another pool");
  TransformerDecodeWorkspace views;
  auto slots = inventory_.try_acquire_contiguous(
      count, rows_per_request, credit ? &credit->claim_ : nullptr,
      [&](std::size_t first) {
        views = make_view(first, count * rows_per_request, count);
      });
  if (!slots)
    return std::nullopt;
  return Lease(*this, std::move(*slots), rows_per_request, std::move(views));
}

std::optional<TransformerDecodeWorkspacePool::Lease>
TransformerDecodeWorkspacePool::try_acquire_contiguous(
    const TransformerCohortRowPlan &rows, LayerClaim *credit) {
  if (credit && credit->owner_ != this)
    throw std::invalid_argument("workspace loan belongs to another pool");
  if (rows.maximum_member_rows() > plan_->maximum_rows_per_request_)
    throw std::invalid_argument("invalid decode workspace token row count");
  const auto slots =
      compact_slot_count(rows.total_rows(), rows.members().size());
  if (slots > program_capacity())
    return std::nullopt;
  auto lease =
      try_acquire_contiguous(slots, plan_->maximum_rows_per_request_, credit);
  if (lease) {
    lease->workspace_ =
        make_view(lease->first_, rows.total_rows(), rows.members().size());
    lease->token_rows_ = rows.total_rows();
    lease->member_capacity_ = rows.members().size();
  }
  return lease;
}

std::size_t TransformerDecodeWorkspacePool::compact_slot_count(
    std::size_t token_rows, std::size_t members) const {
  // O(R) for R planned resources under the caller's backend metadata lock;
  // this only reads immutable geometry and performs no GPU call or wait.
  // The selected tensor inventory owns the per-member observation; the shared
  // slot owner applies the same compact row arithmetic in native and CPU paths.
  return inventory_.compact_slot_count(
      token_rows, members,
      plan_->has_member_major_resources());
}

std::optional<TransformerDecodeWorkspacePool::Lease>
TransformerDecodeWorkspacePool::try_acquire_compact(
    std::size_t first, std::size_t token_rows, std::size_t members,
    LayerClaim *credit) {
  const auto slots = compact_slot_count(token_rows, members);
  auto lease = credit
      ? credit->try_lend(first, slots, plan_->maximum_rows_per_request_)
      : try_acquire(first, slots, plan_->maximum_rows_per_request_);
  if (lease) {
    // Reserve rounded storage, but expose only the invocation's useful rows.
    // Whole-token epilogue and provider shape checks must not see pool padding.
    lease->workspace_ = make_view(lease->first_, token_rows, members);
    lease->token_rows_ = token_rows;
    lease->member_capacity_ = members;
  }
  return lease;
}

bool TransformerDecodeWorkspacePool::can_claim_cpu_return(
    std::span<const std::size_t> member_rows, std::size_t pre_overlap) const {
  return inventory_.can_claim_cpu_return(member_rows, pre_overlap);
}

std::optional<TransformerDecodeWorkspacePool::LayerClaim>
TransformerDecodeWorkspacePool::try_claim_cpu_return(
    std::span<const std::size_t> member_rows, std::uint64_t cohort_serial,
    std::size_t layer, std::size_t pre_overlap) {
  auto claim = inventory_.try_claim_cpu_return(member_rows, cohort_serial,
                                               layer, pre_overlap);
  if (!claim)
    return std::nullopt;
  return LayerClaim(*this, std::move(*claim));
}

TransformerDecodeWorkspacePool::Lease::Lease(
    TransformerDecodeWorkspacePool &owner,
    TransformerWorkspaceSlotInventory::Lease slots,
    std::size_t rows_per_request, TransformerDecodeWorkspace workspace)
    : owner_(&owner), first_(slots.first_row_slot()),
      count_(slots.slot_count()), token_rows_(count_ * rows_per_request),
      member_capacity_(count_), workspace_(std::move(workspace)),
      slots_(std::move(slots)) {}

TransformerDecodeWorkspacePool::Lease::Lease(Lease &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), first_(other.first_),
      count_(other.count_), token_rows_(other.token_rows_),
      member_capacity_(other.member_capacity_),
      workspace_(std::move(other.workspace_)), slots_(std::move(other.slots_)) {
}

TransformerDecodeWorkspacePool::Lease &
TransformerDecodeWorkspacePool::Lease::operator=(Lease &&other) noexcept {
  if (this != &other) {
    reset();
    owner_ = std::exchange(other.owner_, nullptr);
    first_ = other.first_;
    count_ = other.count_;
    token_rows_ = other.token_rows_;
    member_capacity_ = other.member_capacity_;
    workspace_ = std::move(other.workspace_);
    slots_ = std::move(other.slots_);
  }
  return *this;
}

TransformerDecodeWorkspacePool::Lease::~Lease() { reset(); }

void TransformerDecodeWorkspacePool::Lease::reset() noexcept {
  workspace_ = {};
  owner_ = nullptr;
  slots_.reset();
}

TransformerDecodeWorkspacePool::LayerClaim::LayerClaim(
    TransformerDecodeWorkspacePool &owner,
    TransformerWorkspaceSlotInventory::LayerClaim claim) noexcept
    : owner_(&owner), claim_(std::move(claim)) {}
TransformerDecodeWorkspacePool::LayerClaim::LayerClaim(
    LayerClaim &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      claim_(std::move(other.claim_)) {}
TransformerDecodeWorkspacePool::LayerClaim &
TransformerDecodeWorkspacePool::LayerClaim::operator=(
    LayerClaim &&other) noexcept {
  if (this != &other) {
    reset();
    owner_ = std::exchange(other.owner_, nullptr);
    claim_ = std::move(other.claim_);
  }
  return *this;
}

TransformerDecodeWorkspacePool::LayerClaim::~LayerClaim() { reset(); }

void TransformerDecodeWorkspacePool::LayerClaim::reset() noexcept {
  owner_ = nullptr;
  claim_.reset();
}

void TransformerDecodeWorkspacePool::LayerClaim::retire_pre_overlap() noexcept {
  claim_.retire_pre_overlap();
}

TransformerDecodeWorkspacePool::LayerClaim
TransformerDecodeWorkspacePool::LayerClaim::split_one(std::size_t rows) {
  auto *owner = owner_;
  auto claim = claim_.split_one(rows);
  if (!claim_)
    owner_ = nullptr;
  return LayerClaim(*owner, std::move(claim));
}

std::optional<TransformerDecodeWorkspacePool::Lease>
TransformerDecodeWorkspacePool::LayerClaim::try_acquire(
    std::size_t rows_per_request, LayerClaim *credit) {
  if (credit == this || (credit && credit->owner_ != owner_))
    throw std::invalid_argument(
        "CPU-return credit belongs to another claim or pool");
  auto *owner = owner_;
  const auto count = claim_.slots();
  TransformerDecodeWorkspace views;
  auto slots = claim_.try_acquire(
      rows_per_request, credit ? &credit->claim_ : nullptr,
      [&](std::size_t first) {
        views = owner->make_view(first, count * rows_per_request, count);
      });
  if (!slots)
    return std::nullopt;
  owner_ = nullptr;
  return Lease(*owner, std::move(*slots), rows_per_request, std::move(views));
}

bool TransformerDecodeWorkspacePool::LayerClaim::can_lend(
    std::size_t first, std::size_t count, std::size_t rows_per_request) const {
  return claim_.can_lend(first, count, rows_per_request);
}

std::optional<TransformerDecodeWorkspacePool::Lease>
TransformerDecodeWorkspacePool::LayerClaim::try_lend(
    std::size_t first, std::size_t count, std::size_t rows_per_request) {
  TransformerDecodeWorkspace views;
  auto slots = claim_.try_lend(
      first, count, rows_per_request, [&](std::size_t selected) {
        views = owner_->make_view(selected, count * rows_per_request, count);
      });
  if (!slots)
    return std::nullopt;
  return Lease(*owner_, std::move(*slots), rows_per_request, std::move(views));
}

// Derive every subview from the same resource inventory as the aggregate view.
// Token rows are compact; per-member parameters use the independent slot index.
TransformerDecodeWorkspace TransformerDecodeWorkspacePool::Lease::member_view(
    std::size_t row_begin, std::size_t rows, std::size_t member) const {
  const auto total = token_rows_;
  if (!owner_ || !rows || member >= member_capacity_ || row_begin > total ||
      rows > total - row_begin)
    throw std::invalid_argument("invalid cyclic workspace member range");
  TransformerDecodeWorkspace result;
  auto parent = workspace_;
  for (const auto &resource : owner_->plan_->graph_resources_) {
    const auto &tensor = resource.destination(parent);
    const auto width = tensor.desc().element_count /
                       (resource.per_token_row ? total : count_);
    auto desc = TransformerDecodeWorkspaceLayout::rows_desc(
        tensor.desc().dtype, resource.per_token_row ? rows : 1, width);
    if (resource.desc.shape.size() == 2)
      desc.shape = {
          static_cast<std::int64_t>(resource.per_token_row ? rows : 1),
          static_cast<std::int64_t>(width)};
    const auto offset = (resource.per_token_row ? row_begin : member) * width *
                        tensor_dtype_size(tensor.desc().dtype);
    const auto bytes = desc.byte_size;
    resource.destination(result) = TensorHandle(
        std::move(desc), tensor.storage(), tensor.offset_bytes() + offset, bytes);
  }
  return result;
}

// Construct views and both leases before publishing admission. RAII unwinds
// a tentative workspace if bridge validation/allocation fails.
std::optional<TransformerCyclicGpuInterval>
TransformerCyclicGpuInterval::try_reserve(
    TransformerDecodeWorkspacePool &workspace,
    PhysicalAttentionBridgeCohortPool &bridge, std::size_t first,
    std::size_t members, std::size_t rows_per_member,
    PhysicalAttentionBridgeWidths widths) {
  const std::vector<std::size_t> rows(members, rows_per_member);
  return try_reserve(workspace, bridge, first, rows, widths);
}

// Physical request slots keep their planned capacity; the selected bridge and
// member ranges cover only actual token rows, without padding unequal chunks.
std::optional<TransformerCyclicGpuInterval>
TransformerCyclicGpuInterval::try_reserve(
    TransformerDecodeWorkspacePool &workspace,
    PhysicalAttentionBridgeCohortPool &bridge, std::size_t first,
    std::span<const std::size_t> member_rows,
    PhysicalAttentionBridgeWidths widths,
    TransformerDecodeWorkspacePool::LayerClaim *credit) {
  if (member_rows.empty())
    throw std::invalid_argument("cyclic interval has no member rows");
  std::size_t total_rows = 0;
  std::size_t maximum_rows = 0;
  for (const auto rows : member_rows) {
    if (!rows)
      throw std::invalid_argument("cyclic interval has an empty member");
    const auto sum = checked::try_add(total_rows, rows);
    if (!sum)
      throw std::overflow_error("cyclic interval rows overflow");
    total_rows = sum.value();
    maximum_rows = std::max(maximum_rows, rows);
  }
  // Observe both pools before acquiring either one. Their caller holds the
  // backend metadata lock across this check and acquisition.
  if (credit && credit->owner_ != &workspace)
    throw std::invalid_argument("cyclic workspace credit belongs to another pool");
  const auto row_capacity = workspace.plan_->maximum_rows_per_request();
  if (maximum_rows > row_capacity)
    throw std::invalid_argument("invalid cyclic workspace token row count");
  const auto slots = workspace.compact_slot_count(total_rows, member_rows.size());
  if (first >= workspace.program_capacity())
    throw std::invalid_argument("invalid decode workspace row range");
  if (slots > workspace.program_capacity() - first)
    return std::nullopt;
  const bool workspace_ready = credit
      ? credit->can_lend(first, slots, row_capacity)
      : workspace.can_acquire(first, slots, row_capacity);
  if (!workspace_ready ||
      bridge.program_capacity_in_use() == bridge.program_capacity())
    return std::nullopt;
  auto lease = workspace.try_acquire_compact(first, total_rows,
                                             member_rows.size(), credit);
  if (!lease)
    process_fatal_invariant("cyclic workspace admission changed under owner lock");
  auto transfer = bridge.acquire_program(widths, total_rows);
  return TransformerCyclicGpuInterval(
      Backing(std::move(*lease), std::move(transfer)), member_rows.size(),
      maximum_rows, total_rows);
}

std::optional<TransformerCyclicGpuInterval>
TransformerCyclicGpuInterval::try_reserve_cpu_return(
    TransformerDecodeWorkspacePool::LayerClaim &claim,
    PhysicalAttentionBridgeProgramLease &output_bridge, std::size_t rows,
    TransformerDecodeWorkspacePool::LayerClaim *credit) {
  if (!claim || claim.slots() != 1 || !output_bridge || !rows)
    throw std::invalid_argument("invalid cyclic CPU-return claim");
  auto lease = claim.try_acquire(rows, credit);
  if (!lease)
    return std::nullopt;
  return TransformerCyclicGpuInterval(
      Backing(std::move(*lease), std::move(output_bridge), true),
      1, rows, rows);
}

bool TransformerCyclicGpuInterval::prepare_input_bridge(
    PhysicalAttentionBridgeCohortPool &pool,
    PhysicalAttentionBridgeWidths widths) {
  auto acquire = [&](std::size_t rows)
      -> std::optional<PhysicalAttentionBridgeProgramLease> {
    if (pool.program_capacity_in_use() == pool.program_capacity())
      return {};
    return pool.acquire_program(widths, rows);
  };
  return prepare_retained_input_bridge(rows_, acquire);
}

// The common row owner publishes claims only after native view construction.
std::optional<TransformerCyclicGpuInterval::Member>
TransformerCyclicGpuInterval::try_claim(std::size_t rows) {
  auto member = rows_.try_claim(
      rows,
      [&](std::size_t first, std::size_t count,
          std::size_t slot) -> std::optional<TransformerDecodeWorkspace> {
        return rows_.backing().workspace.member_view(first, count, slot);
      },
      rows_ &&bool(rows_.backing().workspace));
  if (!member)
    return std::nullopt;
  return Member(std::move(*member));
}

std::size_t TransformerCyclicGpuInterval::member_capacity() const noexcept {
  return rows_.member_capacity();
}
std::size_t TransformerCyclicGpuInterval::workspace_slots() const noexcept {
  return rows_ && rows_.backing().workspace
             ? rows_.backing().workspace.slot_count()
             : 0;
}
bool TransformerCyclicGpuInterval::reader_available() const noexcept {
  return rows_.reader_available();
}
TransformerCyclicGpuInterval::Reader TransformerCyclicGpuInterval::pin(
    const vulformer::SourceLocation location) {
  return Reader(rows_.pin(location));
}
void TransformerCyclicGpuInterval::Reader::release_workspace_after_cpu_pre() {
  if (!rows_ || !rows_.backing().workspace)
    throw std::logic_error("cyclic CPU-return workspace is not live");
  rows_.backing().workspace = {};
}
std::size_t TransformerCyclicGpuInterval::Reader::workspace_slots() const noexcept {
  return rows_ && rows_.backing().workspace
             ? rows_.backing().workspace.slot_count()
             : 0;
}
std::size_t TransformerCyclicGpuInterval::Reader::member_count() const noexcept {
  return rows_.member_count();
}
bool TransformerCyclicGpuInterval::output_only_bridge() const noexcept {
  return rows_ && rows_.backing().output_only_bridge;
}
bool TransformerCyclicGpuInterval::can_compact_members(
    std::span<Member *> members) const {
  return rows_.can_compact_members(members, [](Member *member) {
    return member ? &member->rows_ : nullptr;
  });
}
bool TransformerCyclicGpuInterval::compact_members(
    std::span<Member *> members) {
  return rows_.compact_members(
      members, [](Member *member) { return member ? &member->rows_ : nullptr; },
      [&](std::size_t first, std::size_t count, std::size_t slot) {
        return rows_.backing().workspace.member_view(first, count, slot);
      });
}

std::size_t TransformerCyclicGpuInterval::Member::row_begin() const noexcept {
  return rows_.row_begin();
}
std::size_t TransformerCyclicGpuInterval::Member::rows() const noexcept {
  return rows_.rows();
}
const TransformerDecodeWorkspace &
TransformerCyclicGpuInterval::Member::workspace() const noexcept {
  return rows_.view();
}
TensorHandle TransformerCyclicGpuInterval::Member::bridge_device_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t width) const {
  return rows_.backing().bridge.device_slice(semantic, width, rows_.row_begin(),
                                             rows_.rows());
}
TensorHandle TransformerCyclicGpuInterval::Member::bridge_staging_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t width) const {
  return rows_.backing().bridge.staging_slice(semantic, width,
                                              rows_.row_begin(), rows_.rows());
}
const TransformerDecodeWorkspace &
TransformerCyclicGpuInterval::Reader::workspace() const noexcept {
  return rows_.backing().workspace.workspace();
}

TensorHandle TransformerCyclicGpuInterval::Reader::bridge_device_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t width) const {
  return rows_.backing().bridge.device_slice(semantic, width, 0,
                                             rows_.total_rows());
}
TensorHandle TransformerCyclicGpuInterval::Reader::bridge_staging_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t width) const {
  return rows_.backing().bridge.staging_slice(semantic, width, 0,
                                              rows_.total_rows());
}

} // namespace vulformer
#endif
