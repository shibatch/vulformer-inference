#include "transformer_ordinary_arguments.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/checked/checked.hpp"
#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "execution/vulkan_provider/quantized_vulkan_gemm.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "model_utils.hpp"
#include "tensor_slice_lowering.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                       vk::BufferUsageFlagBits::eTransferDst |
                       vk::BufferUsageFlagBits::eTransferSrc;
constexpr auto properties = vk::MemoryPropertyFlagBits::eHostVisible |
                            vk::MemoryPropertyFlagBits::eHostCoherent;
constexpr std::size_t kBaseProjectionStages = 9;
constexpr std::size_t base_pointwise_stages = 26;
constexpr std::size_t query_gate_stages = 3;
constexpr std::size_t routed_stages = 9;
constexpr std::size_t batched_ple_stages = 5;
constexpr std::size_t sampling_stages = 5;
constexpr std::size_t sampling_row_words = 4; // Raw64 draw and token/status.
constexpr std::size_t attention_cohort_bytes =
    kSingleGpuDecodeCohortArgumentBytes;
constexpr std::size_t activation_import_frames = 2;
constexpr std::size_t embedding_image_frames = 1;

std::size_t pointwise_stage_count(bool query_output_gate,
                                  std::size_t recurrent_core_stages) {
  const auto count = checked::try_add(
      base_pointwise_stages + (query_output_gate ? query_gate_stages : 0),
      recurrent_core_stages);
  if (!count)
    throw std::overflow_error("ordinary recurrent stage inventory overflows");
  return count.value();
}

std::size_t ordinary_base_frames(std::size_t projection_rows) {
  const auto doubled = checked::try_multiply(projection_rows, std::size_t{2});
  if (!doubled)
    throw std::overflow_error("ordinary argument base frames overflow");
  // The two variable-width ranges are embedding gather and vocabulary
  // projection. Their fixed companions are embedding scale, terminal norm,
  // softcap and argmax, followed by import and image frames.
  constexpr std::size_t fixed_embedding_and_terminal_frames = 4;
  const auto total = checked::try_add(
      doubled.value(), fixed_embedding_and_terminal_frames +
                           activation_import_frames + embedding_image_frames);
  if (!total)
    throw std::overflow_error("ordinary argument base frames overflow");
  return total.value();
}

std::size_t projection_stage_index(std::size_t stage) {
  switch (stage) {
  case 1:
    return 0; // query
  case 2:
    return 1; // key
  case 3:
    return 2; // value
  case 6:
    return 3; // attention output
  case 9:
    return 4; // FFN gate
  case 10:
    return 5; // FFN up
  case 12:
    return 6; // FFN down
  case 20:
    return 7; // PLE gate
  case 22:
    return 8; // PLE projection
  case TransformerOrdinaryArgumentsPlan::recurrent_alpha_projection_stage:
    return kBaseProjectionStages;
  default:
    throw std::invalid_argument("ordinary projection stage is unknown");
  }
}

std::size_t pointwise_stage_index(std::size_t stage) {
  switch (stage) {
  case 7:
    return 0; // first residual
  case 8:
    return 1; // post-attention norm
  case 11:
    return 2; // FFN activation
  case 13:
    return 3; // final residual / routed bridge
  case 16:
    return 4; // pre-FFN norm
  case 17:
    return 5; // post-FFN norm
  case 19:
    return 6; // layer scalar
  case 21:
    return 7; // PLE activation
  case 23:
    return 8; // PLE norm
  case 24:
    return 9; // PLE residual
  case 25:
    return 10; // PLE scalar
  case 32:
    return 11; // routed final residual
  case 35:
    return 12; // hybrid expert pre-norm
  case 36:
    return 13; // hybrid expert post-norm
  case 37:
    return 14; // hybrid merge
  case 38:
    return 15; // hybrid output norm
  case 40:
    return 16; // shared-expert gate projection
  case 41:
    return 17; // shared-expert gate multiply
  case 31:
    return 18; // routed contribution merge
  case 29:
    return 19; // routed grouped activation
  case 4:
    return 20; // ordinary RoPE
  case 0:
    return 21; // input norm
  case 14:
    return 22; // query norm
  case 15:
    return 23; // key norm
  case 18:
    return 24; // value norm
  case TransformerOrdinaryArgumentsPlan::cyclic_predecessor_copy_stage:
    return 25; // phase-owned predecessor activation copy
  case TransformerOrdinaryArgumentsPlan::query_unpack_stage:
    return base_pointwise_stages; // compact Q extraction
  case TransformerOrdinaryArgumentsPlan::query_gate_copy_stage:
    return base_pointwise_stages + 1; // request-owned gate preservation
  case TransformerOrdinaryArgumentsPlan::attention_output_gate_stage:
    return base_pointwise_stages + 2; // attention context gate
  default:
    throw std::invalid_argument("ordinary pointwise stage is unknown");
  }
}

// The ordinary slot frame holds activation and optional expert weight roots.
// Each routed or projection frame
// occupies a separate aligned stride in the same startup allocation; the
// widest packed projection publishes activation and weight pointers together.
std::size_t frame_stride() {
  const auto stride = checked::try_align_up(
      std::max({SingleGpuFloat32RmsNormSpec::argument_bytes,
                SingleGpuFloat32ResidualRmsNormSpec::argument_bytes,
                RetainedSingleGpuFloat32Program::gemm_argument_bytes,
                kQuantizedVulkanGemmMaximumArgumentFrameBytes,
                SingleGpuFloat32SplitHalfRopeSpec::argument_bytes,
                VulkanInvocationFrameLayout::routed_float32_bytes}),
      kQuantizedVulkanResidentArenaAlignment);
  if (!stride)
    throw std::overflow_error("ordinary argument alignment overflows");
  return stride.value();
}

std::size_t attention_cohort_frames(std::size_t frame_bytes) {
  // The reader spans whole aligned frames; the writer owns the next frame.
  // Its descriptor-bank validation requires the same alignment as the reader.
  return (attention_cohort_bytes + frame_bytes - 1) / frame_bytes +
         (64 + frame_bytes - 1) / frame_bytes;
}

std::size_t slot_stride(std::size_t layer_count, std::size_t core_banks,
                        std::size_t frame_bytes, std::size_t projection_rows,
                        std::size_t pointwise_stage_count, std::size_t projection_stages) {
  const auto bank_frames = checked::try_multiply(layer_count, core_banks);
  if (!bank_frames)
    throw std::overflow_error("ordinary projection frames overflow");
  const auto stage_frames =
      checked::try_multiply(projection_stages, projection_rows);
  if (!stage_frames)
    throw std::overflow_error("ordinary projection frames overflow");
  const auto projection_frames =
      checked::try_multiply(bank_frames.value(), stage_frames.value());
  if (!projection_frames)
    throw std::overflow_error("ordinary projection frames overflow");
  const auto layer_frames = checked::try_multiply(
      layer_count, routed_stages + attention_cohort_frames(frame_bytes));
  if (!layer_frames)
    throw std::overflow_error("ordinary routed frames overflow");
  const auto base_frames =
      checked::try_add(layer_frames.value(),
                       ordinary_base_frames(projection_rows));
  if (!base_frames)
    throw std::overflow_error("ordinary argument slot stride overflows");
  const auto frames =
      checked::try_add(base_frames.value(), projection_frames.value());
  if (!frames)
    throw std::overflow_error("ordinary argument slot stride overflows");
  const auto pointwise_frames =
      checked::try_multiply(bank_frames.value(), pointwise_stage_count);
  if (!pointwise_frames)
    throw std::overflow_error("ordinary pointwise frames overflow");
  const auto all_frames =
      checked::try_add(frames.value(), pointwise_frames.value());
  if (!all_frames)
    throw std::overflow_error("ordinary argument slot stride overflows");
  const auto bytes = checked::try_multiply(all_frames.value(), frame_bytes);
  if (!bytes)
    throw std::overflow_error("ordinary argument slot stride overflows");
  return bytes.value();
}

std::size_t compiled_root_bytes(std::size_t layer_count) {
  const auto cells = checked::try_multiply(
      layer_count,
      TransformerOrdinaryArgumentsPlan::compiled_projection_stage_slots);
  if (!cells)
    throw std::overflow_error("compiled projection root count overflows");
  const auto bytes = checked::try_multiply(
      cells.value(), sizeof(VulkanBufferInvocationAddress));
  if (!bytes)
    throw std::overflow_error("compiled projection root bytes overflow");
  return bytes.value();
}

// One inventory defines the logical allocation and every checked frame bound.
TensorDesc allocation_desc(std::size_t slots, std::size_t stride,
                           std::size_t frame_bytes,
                           std::size_t routed_banks,
                           std::size_t routed_chunks,
                           std::size_t layer_count) {
  if (!slots)
    return {};
  const auto slot_bytes = checked::try_multiply(slots, stride);
  const auto batch_bytes =
      checked::try_multiply(batched_ple_stages, frame_bytes);
  const auto chunk_frames =
      checked::try_multiply(routed_banks, routed_chunks);
  if (!slot_bytes || !batch_bytes || !chunk_frames)
    throw std::overflow_error("ordinary argument slots are not representable");
  const auto chunk_bytes =
      checked::try_multiply(chunk_frames.value(), frame_bytes);
  if (!chunk_bytes)
    throw std::overflow_error("ordinary argument slots are not representable");
  const auto base_bytes =
      checked::try_add(slot_bytes.value(), batch_bytes.value());
  if (!base_bytes)
    throw std::overflow_error("ordinary argument slots are not representable");
  const auto bytes =
      checked::try_add(base_bytes.value(), chunk_bytes.value());
  if (!bytes)
    throw std::overflow_error("ordinary argument slots are not representable");
  const auto complete_bytes =
      checked::try_add(bytes.value(), compiled_root_bytes(layer_count));
  if (!complete_bytes)
    throw std::overflow_error("ordinary argument roots are not representable");
  const auto words = checked::try_narrow<std::int64_t>(complete_bytes.value() /
                                                       sizeof(std::uint32_t));
  if (!words)
    throw std::overflow_error("ordinary argument shape overflows");
  return TensorDesc::u32({words.value()});
}
// Append result data rather than inserting it among argument frames. Existing
// recorded-frame and compiled-root addresses keep their exact relative layout.
TensorDesc append_selected_token_storage(std::size_t command_bytes,
                                        std::size_t slots) {
  if (!slots)
    return {};
  const auto data = checked::try_multiply(slots, sizeof(std::uint32_t));
  if (!data)
    throw std::overflow_error("selected token storage extent overflows");
  const auto bytes = checked::try_add(command_bytes, data.value());
  if (!bytes)
    throw std::overflow_error("selected token storage extent overflows");
  const auto words = checked::try_narrow<std::int64_t>(
      bytes.value() / sizeof(std::uint32_t));
  if (!words)
    throw std::overflow_error("selected token storage shape overflows");
  return TensorDesc::u32({words.value()});
}
// Align the new appendix without moving any prior frame/root/token cell.
// The admitted policy and peak are shared across ordered verification rows.
std::size_t sampling_aligned_offset(std::size_t bytes) {
  const auto result = checked::try_align_up(bytes, kQuantizedVulkanResidentArenaAlignment);
  if (!result) throw std::overflow_error("sampling appendix alignment overflows");
  return result.value();
}
std::size_t sampling_data_bytes(std::size_t rows) {
  const auto words = checked::try_multiply(rows, sampling_row_words);
  const auto total = words ? checked::try_add(words.value(), kVulkanSamplingParameterWords + 1)
                           : checked::Result<std::size_t>::failure();
  const auto bytes = total ? checked::try_multiply(total.value(), sizeof(std::uint32_t))
                           : checked::Result<std::size_t>::failure();
  if (!rows || !bytes) throw std::overflow_error("sampling data bytes overflow");
  return sampling_aligned_offset(bytes.value());
}
std::size_t sampling_slot_stride(std::size_t frame_bytes, std::size_t rows) {
  const auto frames = checked::try_multiply(rows, sampling_stages);
  const auto frame_total = frames ? checked::try_multiply(frames.value(), frame_bytes)
                                  : checked::Result<std::size_t>::failure();
  const auto stride = frame_total ? checked::try_add(sampling_data_bytes(rows), frame_total.value())
                                  : checked::Result<std::size_t>::failure();
  if (!stride) throw std::overflow_error("sampling slot bytes overflow");
  return stride.value();
}
TensorDesc append_sampling_storage(std::size_t offset, std::size_t slot_stride,
                                   std::size_t slots, std::size_t mask_words,
                                   const TensorDesc &command_only) {
  if (!slots || !mask_words) return command_only;
  const auto slot_bytes = checked::try_multiply(slots, slot_stride);
  const auto mask_elements = checked::try_multiply(slots, mask_words);
  const auto mask_bytes = mask_elements ? checked::try_multiply(
      mask_elements.value(), sizeof(std::uint32_t)) : checked::Result<std::size_t>::failure();
  const auto body_end = slot_bytes ? checked::try_add(offset, slot_bytes.value())
                                   : checked::Result<std::size_t>::failure();
  const auto end = body_end && mask_bytes ? checked::try_add(body_end.value(), mask_bytes.value())
                                         : checked::Result<std::size_t>::failure();
  if (!end) throw std::overflow_error("sampling appendix bytes overflow");
  const auto words = checked::try_narrow<std::int64_t>(end.value() / sizeof(std::uint32_t));
  if (!words) throw std::overflow_error("sampling appendix shape overflows");
  return TensorDesc::u32({words.value()});
}
using Qwen4Stage = TransformerOrdinaryArgumentsPlan::Qwen4Stage;
constexpr auto qwen4_base_frames = static_cast<std::size_t>(Qwen4Stage::Count);
constexpr auto qwen4_sparse_first = static_cast<std::size_t>(Qwen4Stage::IndexPool);
constexpr auto qwen4_sparse_frames = qwen4_base_frames - qwen4_sparse_first;
constexpr std::array qwen4_packed_projection_stages{
    Qwen4Stage::AttentionDown, Qwen4Stage::AttentionUp, Qwen4Stage::AttentionInjectionProjection,
    Qwen4Stage::FfnDown, Qwen4Stage::FfnUp, Qwen4Stage::FfnInjectionProjection,
    Qwen4Stage::HeadDown, Qwen4Stage::HeadUp, Qwen4Stage::PleKeyProjection,
    Qwen4Stage::PleValueProjection, Qwen4Stage::IndexQueryProjection, Qwen4Stage::IndexKeyProjection,
    Qwen4Stage::DraftTokenProjection};
std::size_t qwen4_frame_bytes(std::size_t frame_stride, std::size_t blocks) {
  return checked_mul(checked_add(qwen4_base_frames, checked_mul(blocks, qwen4_sparse_frames)),
                     frame_stride);
}
std::size_t qwen4_page_bytes(std::size_t pages) {
  return checked_mul(pages, 2 * sizeof(vk::DeviceAddress));
}
TensorDesc append_qwen4_frames(const TensorDesc &ordinary, std::size_t offset,
                                std::size_t slots, std::size_t slot_stride) {
  if (!slot_stride)
    return ordinary;
  const auto bytes = checked_add(offset, checked_mul(slots, slot_stride));
  return TensorDesc::u32({to_int64_checked(bytes / sizeof(std::uint32_t))});
}
} // namespace

TransformerOrdinaryArgumentsPlan::TransformerOrdinaryArgumentsPlan(
    std::size_t request_slots, std::size_t layer_count, std::size_t core_banks,
    std::size_t routed_banks, std::size_t routed_chunks,
    std::size_t maximum_projection_rows, std::size_t sampling_vocabulary_size,
    bool query_output_gate, std::size_t recurrent_core_stages,
    bool separate_recurrent_gates, std::size_t sampling_rows, bool qwen4_stages,
    std::size_t qwen4_sparse_pages, bool qwen4_packed_projections,
    std::size_t qwen4_packed_draft_streams)
    : request_slots_(request_slots), layer_count_(layer_count),
      core_banks_(core_banks), routed_banks_(routed_banks),
      routed_chunks_(routed_chunks),
      projection_rows_(std::max<std::size_t>(1, maximum_projection_rows)),
      projection_stage_count_(kBaseProjectionStages + std::size_t(separate_recurrent_gates)),
      recurrent_core_stages_(recurrent_core_stages),
      pointwise_stage_count_(pointwise_stage_count(query_output_gate, recurrent_core_stages_)),
      frame_stride_(frame_stride()),
      slot_stride_(slot_stride(layer_count_, core_banks_, frame_stride_,
                               projection_rows_, pointwise_stage_count_, projection_stage_count_)),
      command_payload_bytes_(allocation_desc(request_slots_, slot_stride_,
                                             frame_stride_, routed_banks_,
                                             routed_chunks_, layer_count_)
                                 .byte_size),
      sampling_vocabulary_(sampling_vocabulary_size), sampling_rows_(sampling_rows),
      sampling_offset_(sampling_aligned_offset(
          append_selected_token_storage(command_payload_bytes_, request_slots_)
              .byte_size)),
      sampling_slot_stride_(sampling_slot_stride(frame_stride_, sampling_rows_)),
      sampling_mask_words_(sampling_vocabulary_size / 32 +
                           (sampling_vocabulary_size % 32 != 0)),
      qwen4_stages_(qwen4_stages),
      qwen4_sparse_pages_(qwen4_sparse_pages),
      qwen4_sparse_blocks_(qwen4_sparse_pages_
          ? checked::try_ceil_div(projection_rows_, qwen4_sparse_rows).value() : 0),
      qwen4_packed_projection_offset_(qwen4_stages_
          ? sampling_aligned_offset(checked_add(
                qwen4_frame_bytes(frame_stride_, qwen4_sparse_blocks_),
                qwen4_page_bytes(qwen4_sparse_pages_))) : 0),
      qwen4_packed_projection_stride_(qwen4_packed_projections
          ? checked_mul(projection_rows_, frame_stride_) : 0),
      qwen4_packed_draft_stride_(qwen4_packed_draft_streams != 0
          ? checked_mul(qwen4_packed_projection_stride_, qwen4_packed_draft_streams) : 0),
      qwen4_slot_stride_(checked_add(
          qwen4_packed_projection_offset_, checked_add(qwen4_packed_draft_stride_,
          checked_mul(qwen4_packed_projection_stages.size(), qwen4_packed_projection_stride_)))),
      ordinary_allocation_(append_sampling_storage(
          sampling_offset_, sampling_slot_stride_, request_slots_,
          sampling_mask_words_,
          append_selected_token_storage(command_payload_bytes_, request_slots_))),
      qwen4_offset_(qwen4_stages_ ? sampling_aligned_offset(ordinary_allocation_.byte_size) : 0),
      allocation_(append_qwen4_frames(
          ordinary_allocation_, qwen4_offset_, request_slots_, qwen4_slot_stride_)) {}

// Heap projection and acquisition use identical usage/properties and extent.
VulkanBufferAllocationRequirement
TransformerOrdinaryArgumentsPlan::allocation_requirement(
    const VulkanRuntime &runtime) const {
  if (!payload_bytes())
    return {};
  return runtime.buffer_allocation_requirement(payload_bytes(), usage,
                                               properties);
}

std::size_t TransformerOrdinaryArgumentsPlan::selected_device_heap_bytes(
    const VulkanRuntime &runtime) const {
  const auto requirement = allocation_requirement(runtime);
  if (requirement.heap_index != runtime.selected_device_local_heap_index())
    return 0;
  const auto bytes = checked::try_narrow<std::size_t>(requirement.bytes);
  if (!bytes)
    throw std::overflow_error("ordinary argument heap charge overflows");
  return bytes.value();
}

TensorHandle TransformerOrdinaryArgumentsPlan::bind(
    VulkanInitializedBufferPool::Lease lease) const {
  if (!lease || lease.size() != payload_bytes())
    throw std::invalid_argument("ordinary argument reservation size mismatch");
  const auto place = lease.buffer().place();
  return TensorHandle(allocation_, TensorStorage::make_vulkan(
      place, TensorMemoryKind::GpuHostVisible, std::move(lease)));
}

void TransformerOrdinaryArgumentsPlan::inherit_selection(
    const TensorHandle &destination, const TransformerOrdinaryArgumentsPlan &previous,
    const TensorHandle &source) const {
  if (request_slots_ != previous.request_slots_ ||
      sampling_vocabulary_ != previous.sampling_vocabulary_ ||
      sampling_rows_ != previous.sampling_rows_ ||
      destination.desc() != allocation_ || source.desc() != previous.allocation_)
    throw std::logic_error("ordinary argument rebind changed sampling geometry");
  auto *to = destination.storage()->vulkan_mapped_data();
  const auto *from = source.storage()->vulkan_mapped_data();
  if (!to || !from)
    throw std::logic_error("ordinary arguments are not persistently mapped");
  std::memcpy(to + destination.offset_bytes() + command_payload_bytes_,
              from + source.offset_bytes() + previous.command_payload_bytes_,
              request_slots_ * sizeof(std::uint32_t));
  if (sampling_vocabulary_)
    std::memcpy(to + destination.offset_bytes() + sampling_offset_,
                from + source.offset_bytes() + previous.sampling_offset_,
                payload_bytes() - sampling_offset_);
}

// The bootstrap bank retains compiled roots across all width changes.
TensorHandle
TransformerOrdinaryArgumentsPlan::allocate(VulkanRuntime &runtime) const {
  if (!payload_bytes())
    return {};
  return TensorHandle(allocation_, TensorStorage::serving_storage(
      runtime, TensorMemoryKind::GpuHostVisible, payload_bytes(), usage, properties,
      VulkanBufferMappingMode::Persistent));
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::compiled_projection_packet(
    const TensorHandle &backing) const {
  if (!backing.is_valid() || backing.desc() != allocation_ || !layer_count_)
    throw std::invalid_argument("compiled projection packet is unavailable");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  const auto bytes = compiled_root_bytes(layer_count_);
  result.offset_bytes += command_payload_bytes_ - bytes;
  result.size_bytes = bytes;
  return result;
}

TensorHandle TransformerOrdinaryArgumentsPlan::selected_token_storage(
    const TensorHandle &backing, std::size_t request_slot) const {
  if (request_slot >= request_slots_ || backing.desc() != allocation_)
    throw std::invalid_argument("selected token slot is outside its bank");
  const auto offset = backing.offset_bytes() + command_payload_bytes_ +
                      request_slot * sizeof(std::uint32_t);
  return TensorHandle(TensorDesc::u32({1}), backing.storage(), offset,
                      sizeof(std::uint32_t));
}

// Borrow one immutable-layout sampling field. Its current request owns all
// writers until exact covering completion; this accessor grants no execution.
TensorHandle TransformerOrdinaryArgumentsPlan::sampling_storage(
    const TensorHandle &backing, std::size_t slot, SamplingData role, std::size_t row) const {
  if (!sampling_vocabulary_ || slot >= request_slots_ || row >= sampling_rows_ ||
      backing.desc() != allocation_)
    throw std::invalid_argument("sampling data is outside its initialized bank");
  std::size_t offset = sampling_offset_ + slot * sampling_slot_stride_;
  std::size_t words = 0;
  switch (role) {
  case SamplingData::Parameters: words = kVulkanSamplingParameterWords; break;
  case SamplingData::Draw:
    offset += (kVulkanSamplingParameterWords + 2 * row) * 4;
    words = 2;
    break;
  case SamplingData::Result:
    offset += (kVulkanSamplingParameterWords + 2 * (sampling_rows_ + row)) * 4;
    words = 2;
    break;
  case SamplingData::Peak:
    offset += (kVulkanSamplingParameterWords + sampling_row_words * sampling_rows_) * 4;
    words = 1;
    break;
  case SamplingData::Suppression:
    offset = sampling_offset_ + request_slots_ * sampling_slot_stride_ + slot * sampling_mask_words_ * 4;
    words = sampling_mask_words_;
    break;
  default: throw std::invalid_argument("unknown sampling data role");
  }
  return TensorHandle(TensorDesc::u32({static_cast<std::int64_t>(words)}), backing.storage(),
                      backing.offset_bytes() + offset, words * 4);
}

TensorHandle TransformerOrdinaryArgumentsPlan::sampling_results(
    const TensorHandle &backing, std::size_t slot, std::size_t rows) const {
  if (!rows || rows > sampling_rows_)
    throw std::invalid_argument("sampling results are outside their initialized bank");
  const auto first = sampling_storage(backing, slot, SamplingData::Result);
  const auto desc = TensorDesc::u32({static_cast<std::int64_t>(rows), 2});
  return TensorHandle(desc, first.storage(), first.offset_bytes(), desc.byte_size);
}

// Separate phase frames coexist under one head command. All radix bytes use
// the same six-pointer frame; their pass number is immutable push geometry.
VulkanBufferSlice TransformerOrdinaryArgumentsPlan::sampling_frame(
    const TensorHandle &backing, std::size_t slot, SamplingStage stage, std::size_t row) const {
  if (!sampling_vocabulary_ || slot >= request_slots_ || row >= sampling_rows_ ||
      backing.desc() != allocation_)
    throw std::invalid_argument("sampling frame is outside its initialized bank");
  std::size_t ordinal = 0, ports = 0;
  switch (stage) {
  case SamplingStage::Maximum: ordinal = 0; ports = 4; break;
  case SamplingStage::Radix: ordinal = 1; ports = 6; break;
  case SamplingStage::Mass: ordinal = 2; ports = 6; break;
  case SamplingStage::Nucleus: ordinal = 3; ports = 2; break;
  case SamplingStage::Cdf: ordinal = 4; ports = 4; break;
  default: throw std::invalid_argument("unknown sampling phase");
  }
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += sampling_offset_ + slot * sampling_slot_stride_ +
      sampling_data_bytes(sampling_rows_) +
      (row * sampling_stages + ordinal) * frame_stride_;
  result.size_bytes = ports * sizeof(VulkanBufferInvocationAddress);
  return result;
}

// Contiguous masks let an existing multi-row greedy dispatch select each
// request's immutable row without another pointer table or descriptor lookup.
VulkanBufferSlice TransformerOrdinaryArgumentsPlan::sampling_suppression_table(
    const TensorHandle &backing) const {
  if (!sampling_vocabulary_ || backing.desc() != allocation_ || !request_slots_)
    throw std::invalid_argument("sampling suppression table is absent");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += sampling_offset_ + request_slots_ * sampling_slot_stride_;
  result.size_bytes = request_slots_ * sampling_mask_words_ * 4;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::compiled_projection_root(
    const TensorHandle &backing, std::size_t layer, std::size_t stage) const {
  if (layer >= layer_count_ ||
      stage >= compiled_projection_stage_slots)
    throw std::invalid_argument("compiled projection root is outside its packet");
  auto result = compiled_projection_packet(backing);
  // Each projection/attention primary publishes its current frame before its
  // consumer. Layer and stage choose the frame, not the recorded root address.
  // Attention also publishes its current table origin in the same root cell.
  // This packet already has multiple cells; no allocation or frame moves.
  result.size_bytes = sizeof(VulkanBufferInvocationAddress) *
      (stage == compiled_attention_stage_slot ? 2 : 1);
  return result;
}

// Every ordinary phase holds its request slot until this frame's consumer
// settles. Index arithmetic is bounded by the already validated allocation.
VulkanBufferSlice
TransformerOrdinaryArgumentsPlan::frame(const TensorHandle &backing,
                                        std::size_t request_slot) const {
  if (request_slot >= request_slots_ || backing.desc() != allocation_)
    throw std::invalid_argument("ordinary argument frame is outside its bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slot * slot_stride_;
  result.size_bytes = (projection_rows_ - 1) * frame_stride_ +
                      kQuantizedVulkanGemmMaximumArgumentFrameBytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::embedding_scale_frame(
    const TensorHandle &backing, std::size_t request_slot) const {
  if (request_slot >= request_slots_ || backing.desc() != allocation_)
    throw std::invalid_argument("embedding scale frame is outside its bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slot * slot_stride_ +
                         projection_rows_ * frame_stride_;
  result.size_bytes = RetainedSingleGpuFloat32Program::binary_argument_bytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::embedding_image_frame(
    const TensorHandle &backing, std::size_t request_slot) const {
  if (request_slot >= request_slots_ || backing.desc() != allocation_)
    throw std::invalid_argument("image embedding frame is outside its bank");
  const auto ordinal = ordinary_base_frames(projection_rows_) -
                       embedding_image_frames;
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slot * slot_stride_ + ordinal * frame_stride_;
  result.size_bytes = RetainedSingleGpuFloat32Program::binary_argument_bytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::finalization_frame(
    const TensorHandle &backing, std::size_t request_slot,
    FinalizationStage stage) const {
  if (request_slot >= request_slots_ || backing.desc() != allocation_)
    throw std::invalid_argument("finalization frame is outside its bank");
  std::size_t ordinal = projection_rows_ + 1;
  std::size_t frames = 1;
  switch (stage) {
  case FinalizationStage::Norm:
    break;
  case FinalizationStage::Projection:
    ++ordinal;
    frames = projection_rows_;
    break;
  case FinalizationStage::Softcap:
    ordinal += projection_rows_ + 1;
    break;
  case FinalizationStage::Argmax:
    ordinal += projection_rows_ + 2;
    break;
  }
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slot * slot_stride_ + ordinal * frame_stride_;
  result.size_bytes = (frames - 1) * frame_stride_ +
      (stage == FinalizationStage::Projection
           ? kQuantizedVulkanGemmMaximumArgumentFrameBytes
           : stage == FinalizationStage::Norm
                 ? SingleGpuFloat32RmsNormSpec::argument_bytes
                 : RetainedSingleGpuFloat32Program::binary_argument_bytes);
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::qwen4_frame(
    const TensorHandle &backing, std::size_t request_slot, Qwen4Stage stage) const {
  const auto ordinal = static_cast<std::size_t>(stage);
  if (!qwen4_stages_ || request_slot >= request_slots_ || ordinal >= qwen4_base_frames ||
      backing.desc() != allocation_)
    throw std::invalid_argument("Qwen 4 invocation frame is outside its bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += qwen4_offset_ + request_slot * qwen4_slot_stride_ +
                         ordinal * frame_stride_;
  result.size_bytes = frame_stride_;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::qwen4_sparse_frame(
    const TensorHandle &backing, std::size_t request_slot, std::size_t block,
    Qwen4Stage stage) const {
  const auto ordinal = static_cast<std::size_t>(stage);
  if (block >= qwen4_sparse_blocks_ ||
      ordinal < qwen4_sparse_first || ordinal >= qwen4_base_frames)
    throw std::invalid_argument("Qwen 4 sparse invocation block is outside its bank");
  auto result = qwen4_frame(backing, request_slot, Qwen4Stage::EmbeddingExpand);
  const auto frame = qwen4_base_frames + block * qwen4_sparse_frames +
                     (ordinal - qwen4_sparse_first);
  result.offset_bytes += frame * frame_stride_;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::qwen4_sparse_page_table(
    const TensorHandle &backing, std::size_t request_slot) const {
  auto result = qwen4_frame(backing, request_slot, Qwen4Stage::EmbeddingExpand);
  result.offset_bytes += qwen4_frame_bytes(frame_stride_, qwen4_sparse_blocks_);
  result.size_bytes = qwen4_page_bytes(qwen4_sparse_pages_);
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::qwen4_packed_projection_frame(
    const TensorHandle &backing, std::size_t request_slot, Qwen4Stage stage) const {
  const auto found = std::ranges::find(qwen4_packed_projection_stages, stage);
  auto result = qwen4_frame(backing, request_slot, Qwen4Stage::EmbeddingExpand);
  if (stage == Qwen4Stage::DraftResidualProjection || stage == Qwen4Stage::DraftJoinedProjection) {
    // A package selects one of these representations. Their wider frame
    // represents all streams and does not overlap the ordinary projections.
    if (!qwen4_packed_draft_stride_)
      throw std::invalid_argument("Qwen 4 packed draft projection has no tiled frame");
    result.offset_bytes += qwen4_packed_projection_offset_ +
        qwen4_packed_projection_stages.size() * qwen4_packed_projection_stride_;
    result.size_bytes = qwen4_packed_draft_stride_;
    return result;
  }
  if (!qwen4_packed_projection_stride_ || found == qwen4_packed_projection_stages.end())
    throw std::invalid_argument("Qwen 4 packed projection has no tiled frame");
  // A packed variant may split the logical rows into several device tiles.
  // The projection owns the same one-frame-per-row bound as ordinary GEMMs.
  result.offset_bytes += qwen4_packed_projection_offset_ +
      static_cast<std::size_t>(found - qwen4_packed_projection_stages.begin()) *
          qwen4_packed_projection_stride_;
  result.size_bytes = qwen4_packed_projection_stride_;
  return result;
}

VulkanBufferSlice
TransformerOrdinaryArgumentsPlan::activation_import_frame(
    const TensorHandle &backing, std::size_t request_slot,
    ActivationImportStage stage) const {
  if (request_slot >= request_slots_ || backing.desc() != allocation_)
    throw std::invalid_argument("activation import frame is outside its bank");
  const auto ordinal = ordinary_base_frames(projection_rows_) -
      activation_import_frames - embedding_image_frames +
      static_cast<std::size_t>(stage);
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slot * slot_stride_ + ordinal * frame_stride_;
  result.size_bytes = RetainedSingleGpuFloat32Program::binary_argument_bytes;
  return result;
}

VulkanBufferSlice
TransformerOrdinaryArgumentsPlan::routed_frame(const TensorHandle &backing,
                                               std::size_t request_slot,
                                               std::size_t layer) const {
  return routed_stage_frame(backing, request_slot, layer, 0);
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::attention_cohort_frame(
    const TensorHandle &backing, std::size_t request_slot,
    std::size_t layer) const {
  if (request_slot >= request_slots_ || layer >= layer_count_ ||
      backing.desc() != allocation_)
    throw std::invalid_argument("ordinary attention arguments exceed their bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slot * slot_stride_ +
                         (ordinary_base_frames(projection_rows_) +
                          layer * attention_cohort_frames(frame_stride_)) *
                             frame_stride_;
  result.size_bytes = attention_cohort_bytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::candidate_write_frame(
    const TensorHandle &backing, std::size_t request_slot,
    std::size_t layer) const {
  auto result = attention_cohort_frame(backing, request_slot, layer);
  result.offset_bytes +=
      ((attention_cohort_bytes + frame_stride_ - 1) / frame_stride_) *
      frame_stride_;
  result.size_bytes = 64; // five complete pointers and six scalar words
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::routed_stage_frame(
    const TensorHandle &backing, std::size_t request_slot, std::size_t layer,
    std::size_t stage) const {
  if (request_slot >= request_slots_ || layer >= layer_count_ ||
      stage >= routed_stages || backing.desc() != allocation_)
    throw std::invalid_argument("ordinary routed arguments exceed their bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes +=
      request_slot * slot_stride_ +
      (ordinary_base_frames(projection_rows_) +
       layer_count_ * attention_cohort_frames(frame_stride_) +
       layer * routed_stages + stage) * frame_stride_;
  result.size_bytes = VulkanInvocationFrameLayout::routed_float32_bytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::projection_frame(
    const TensorHandle &backing, std::size_t request_slot,
    std::size_t core_bank, std::size_t layer, std::size_t stage) const {
  if (request_slot >= request_slots_ || core_bank >= core_banks_ ||
      layer >= layer_count_ || backing.desc() != allocation_)
    throw std::invalid_argument(
        "ordinary projection arguments exceed their bank");
  const auto ordinal = projection_stage_index(stage);
  if (ordinal >= projection_stage_count_)
    throw std::invalid_argument("ordinary projection source was not planned");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes +=
      request_slot * slot_stride_ +
      (ordinary_base_frames(projection_rows_) + layer_count_ *
                              (attention_cohort_frames(frame_stride_) +
                               routed_stages) +
       ((core_bank * layer_count_ + layer) * projection_stage_count_ + ordinal) *
           projection_rows_) *
          frame_stride_;
  result.size_bytes = (projection_rows_ - 1) * frame_stride_ +
                      kQuantizedVulkanGemmMaximumArgumentFrameBytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::pointwise_frame(
    const TensorHandle &backing, std::size_t request_slot,
    std::size_t core_bank, std::size_t layer, std::size_t stage) const {
  if (request_slot >= request_slots_ || core_bank >= core_banks_ ||
      layer >= layer_count_ || backing.desc() != allocation_)
    throw std::invalid_argument(
        "ordinary pointwise arguments exceed their bank");
  const bool recurrent = stage >= recurrent_core_stage_begin;
  if (recurrent && stage - recurrent_core_stage_begin >= recurrent_core_stages_)
    throw std::invalid_argument("ordinary recurrent core stage is not selected");
  const auto ordinal = recurrent
      ? pointwise_stage_count_ - recurrent_core_stages_ + stage - recurrent_core_stage_begin
      : pointwise_stage_index(stage);
  if (ordinal >= pointwise_stage_count_ - (recurrent ? 0 : recurrent_core_stages_))
    throw std::invalid_argument("ordinary query-gate stage is not selected");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes +=
      request_slot * slot_stride_ +
      (ordinary_base_frames(projection_rows_) +
       layer_count_ * (attention_cohort_frames(frame_stride_) + routed_stages) +
       core_banks_ * layer_count_ * projection_stage_count_ * projection_rows_ +
       (core_bank * layer_count_ + layer) * pointwise_stage_count_ + ordinal) *
          frame_stride_;
  result.size_bytes = recurrent
                          ? frame_stride_
                      : stage == 4
                          ? SingleGpuFloat32SplitHalfRopeSpec::argument_bytes
                      : stage == 8
                          ? SingleGpuFloat32ResidualRmsNormSpec::argument_bytes
                      : stage == 40
                          ? RetainedSingleGpuFloat32Program::gemm_argument_bytes
                          : SingleGpuFloat32RmsNormSpec::argument_bytes;
  return result;
}

VulkanBufferSlice
TransformerOrdinaryArgumentsPlan::batched_ple_frame(const TensorHandle &backing,
                                                    std::size_t stage) const {
  if (!request_slots_ || stage >= batched_ple_stages ||
      backing.desc() != allocation_)
    throw std::invalid_argument("batched PLE arguments exceed their bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slots_ * slot_stride_ + stage * frame_stride_;
  result.size_bytes = SingleGpuFloat32RmsNormSpec::argument_bytes;
  return result;
}

VulkanBufferSlice TransformerOrdinaryArgumentsPlan::routed_chunk_frame(
    const TensorHandle &backing, std::size_t routed_bank,
    std::size_t chunk) const {
  if (routed_bank >= routed_banks_ || chunk >= routed_chunks_ ||
      backing.desc() != allocation_)
    throw std::invalid_argument("routed chunk arguments exceed their bank");
  auto result = tensor_handle_to_vulkan_buffer_range(backing);
  result.offset_bytes += request_slots_ * slot_stride_ +
                         (batched_ple_stages +
                          routed_bank * routed_chunks_ + chunk) *
                             frame_stride_;
  result.size_bytes = kQuantizedVulkanGemmMaximumArgumentFrameBytes;
  return result;
}
} // namespace vulformer

#endif
