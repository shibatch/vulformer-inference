#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "core/identity/stable_identity.hpp"
#include "core/process_fatal.hpp"
#include "tensor_slice_lowering.hpp"

#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "execution/vulkan_provider/single_gpu_committed_q10_attention.hpp"
#include "shaders/gemma4_mtp_committed_q10.spv.hpp"
#include "shaders/gemma4_mtp_committed_q10_split.spv.hpp"
#include "execution/vulkan_provider/single_gpu_transformer_unit.hpp"
#include "execution/vulkan_provider/vulkan_invocation_operands.hpp"
#include "execution/vulkan_provider/vulkan_kv_candidate_write.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/vulkan_provider/vulkan_qwen4_indexer.hpp"
#include "kv/kv_block_codec.hpp"

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"
#include "shaders/dtype4_activation_inventory.spv.hpp"
#include "vulkan_dispatch.hpp"

#include "shaders/compact_mla_attention_sealed_summary_fp32.spv.hpp"
#include "shaders/m19_2_paged_attention_reduce_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_correctness_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_correctness_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_correctness_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_q10_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_q8_intdot.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_q10_intdot.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_q8_intdot_generic_split.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_q10_intdot_generic_split.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_split_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_fp32.spv.hpp"
#include "execution/vulkan_provider/vulkan_kernel_requirements.hpp"
#include "shaders/paged_attention_compiled_prefill_tiled_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_prefill_matrix_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_fp16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_encoded_bf16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_fixed_encoded_fp16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_fixed_encoded_bf16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_fp16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_bf16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_llama_q8.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_llama_q10.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_nv2_q10.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_nv2_q8_long256.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_nv2_q8_split256.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_q8_intdot_split.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_q10_intdot_split.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_q8_scalar_tile.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_fixed_split_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_fixed_split_reduce.spv.hpp"
#include "shaders/paged_attention_fixed_nv2_q8_split_reduce.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_fixed_encoded_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_fixed_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_fixed_fp16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_fixed_bf16.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_encoded_correctness_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_encoded_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_encoded_split_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_encoded_q10_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_encoded_q8_intdot.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_encoded_q10_intdot.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_q8_intdot_split.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_q10_intdot_split.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_q8_scalar_tile.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_split_fp32.spv.hpp"
#include "shaders/paged_attention_compiled_decode_split_reduce.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_llama_q8.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_llama_q10.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_nv2_q8.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_nv2_q8_long256.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_nv2_q8_split256.spv.hpp"
#include "shaders/paged_attention_compiled_decode_cohort_nv2_q10.spv.hpp"
#include "shaders/paged_attention_nv2_q8_split_reduce.spv.hpp"
#include "shaders/paged_attention_compiled_decode_write_encoded_fp32.spv.hpp"
#include "shaders/paged_attention_decode_block_fp32.spv.hpp"
#include "shaders/paged_attention_decode_block_fixed_fp32.spv.hpp"
#include "shaders/paged_attention_reduce_fixed_fp32.spv.hpp"
#include "shaders/paged_attention_decode_cohort_fp32.spv.hpp"
#include "shaders/paged_attention_decode_cohort_fixed_fp32.spv.hpp"

#include <sstream>
#include <algorithm>
#include <chrono>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <utility>
#include <vector>

namespace vulformer {
namespace {
std::atomic<bool> attention_workspace_checks{false};
}

void set_attention_workspace_checks_enabled(bool enabled) noexcept {
  attention_workspace_checks.store(enabled, std::memory_order_relaxed);
}

namespace {

[[noreturn]] void admitted_fault(const vulformer::SourceLocation location =
                                     vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("single-GPU paged attention", location);
}

// The physical runtime owns the bounded reason inventory for its lifetime.
void report_compiled_decode_unavailable(VulkanRuntime *runtime,
                                        const char *reason) noexcept {
  if (!runtime || !runtime->report_compiled_decode_unavailable_once(reason))
    return;
  std::fprintf(stderr, "compiled GPU decode unavailable: %s\n", reason);
}

std::uint32_t u32(std::size_t value, const char *name) {
  const auto narrowed = checked::try_narrow<std::uint32_t>(value);
  if (!narrowed)
    throw std::invalid_argument(std::string(name) + " exceeds uint32");
  return narrowed.value();
}

std::int64_t i64(std::size_t value, const char *name) {
  const auto narrowed = checked::try_narrow<std::int64_t>(value);
  if (!narrowed)
    throw std::invalid_argument(std::string(name) + " exceeds int64");
  return narrowed.value();
}

std::size_t float32_bytes(std::size_t elements, const char *name) {
  const auto result = checked::try_multiply(elements, sizeof(float));
  if (!result)
    throw std::length_error(std::string("paged attention ") + name +
                            " overflows");
  return result.value();
}

// All resident summary planning and allocation use the same Vulkan usage.
vk::BufferUsageFlags resident_summary_buffer_usage() {
  return vk::BufferUsageFlagBits::eStorageBuffer |
         vk::BufferUsageFlagBits::eTransferDst |
         vk::BufferUsageFlagBits::eTransferSrc;
}

// A smaller logical summary borrows the exact admitted heap credit without
// allocating the maximum physical shape unless its own heap differs.
std::size_t resident_summary_allocation_bytes(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    std::size_t summary_bytes) {
  auto *future = reservation->attention_workspace_reservation();
  const auto requirement =
      future ? runtime->buffer_allocation_requirement(
                   summary_bytes, resident_summary_buffer_usage())
             : VulkanBufferAllocationRequirement{};
  return reservation->attention_workspace_buffer_bytes(summary_bytes,
                                                       requirement);
}

// One page-native summary buffer borrows the request's admitted peak credit
// until its prepared command and last device reader release the allocation.
std::shared_ptr<TensorStorage> make_resident_summary_storage(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    std::size_t allocation_bytes) {
  const auto usage = resident_summary_buffer_usage();
  if (auto initialized =
          reservation->prepared_attention_workspace_storage(allocation_bytes))
    return initialized;
  const auto prepared =
      reservation->prepared_attention_workspace(allocation_bytes);
  if (prepared.is_valid())
    return TensorStorage::make_vulkan(
        runtime->place(), TensorMemoryKind::GpuDeviceLocal, prepared);
  auto *future = reservation->attention_workspace_reservation();
  return TensorStorage::make_vulkan(
      runtime->place(), TensorMemoryKind::GpuDeviceLocal,
      future
          ? runtime->create_reserved_device_local_buffer(allocation_bytes,
                                                         usage, *future)
          : runtime->create_buffer(allocation_bytes, usage,
                                   vk::MemoryPropertyFlagBits::eDeviceLocal));
}

// Keep error-message construction out of repeated geometry arithmetic. The
// canonical checked operations still decide overflow; this helper owns only
// the attention-specific exception text and runs on the failure branch.
[[gnu::cold, gnu::noinline, noreturn]]
void throw_paged_attention_overflow(const char *name) {
  throw std::length_error(std::string("paged attention ") + name + " overflows");
}

[[gnu::always_inline]] inline
std::size_t checked_mul(std::size_t left, std::size_t right, const char *name) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw_paged_attention_overflow(name);
  return result.value();
}

[[gnu::always_inline]] inline
std::size_t checked_add(std::size_t left, std::size_t right, const char *name) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw_paged_attention_overflow(name);
  return result.value();
}

struct SummaryPushConstants {
  std::uint32_t key_dim;
  std::uint32_t value_dim;
  std::uint32_t token_count;
  std::uint32_t score_transform;
  float score_scale;
  float score_transform_parameter;
  std::uint32_t query_offset;
  std::uint32_t key_offset;
  std::uint32_t value_offset;
  std::uint32_t key_row_stride;
  std::uint32_t value_row_stride;
  std::uint32_t summary_offset;
  std::uint32_t query_head_count;
  std::uint32_t kv_head_count;
  std::uint32_t tasks_per_head;
  std::uint32_t rotary_key_dim;
  std::uint32_t rotary_query_offset;
  std::uint32_t summary_row_stride;
};

// Push slots hold either a complete BDA or two recorded geometry words.
using AttentionPointerWords = std::array<std::uint32_t, 2>;

// Preserve the operand owner's slice bounds while encoding its byte pointer.
AttentionPointerWords attention_operand_address(const VulkanBufferSlice &slice,
                                                std::size_t element_bytes) {
  validate_vulkan_operand_slice(slice, slice.place, slice.size_bytes,
                                element_bytes, "invalid attention operand");
  return std::bit_cast<AttentionPointerWords>(
      slice.buffer.device_address() + slice.offset_bytes);
}
struct SealedSummaryPushConstants {
  SummaryPushConstants base;
  std::uint32_t kv_format;
  std::uint32_t address_alignment_padding = 0;
  std::array<AttentionPointerWords, 5> addresses;
};
static_assert(sizeof(SealedSummaryPushConstants) == 120);
static_assert(offsetof(SealedSummaryPushConstants, addresses) == 80);
// Matches the complete visible-block decode shader. Offsets are converted to
// descriptor-relative values only while its immutable command is recorded.
struct DecodeBlockPushConstants {
  std::uint32_t key_dim;
  std::uint32_t value_dim;
  std::uint32_t token_count;
  std::uint32_t first_page_token;
  std::uint32_t tokens_per_page;
  std::uint32_t score_transform;
  float score_scale;
  float score_transform_parameter;
  std::uint32_t query_offset;
  std::uint32_t key_offset;
  std::uint32_t value_offset;
  std::uint32_t key_row_stride;
  std::uint32_t value_row_stride;
  std::uint32_t key_page_stride;
  std::uint32_t value_page_stride;
  std::uint32_t output_offset;
  std::uint32_t sink_offset;
  std::uint32_t has_sink;
  std::uint32_t query_head_count;
  std::uint32_t kv_head_count;
};
static_assert(sizeof(DecodeBlockPushConstants) == 20 * sizeof(float));
struct FixedDecodeBlockPushConstants {
  DecodeBlockPushConstants base;
  std::array<vk::DeviceAddress, 5> addresses;
};
static_assert(sizeof(FixedDecodeBlockPushConstants) == 120);
// The individual decode shader binds Q, K, V, output and optional sinks.
constexpr std::size_t kDecodeBlockDescriptorCount = 5;

// The cohort variant adds only member addressing. All attention geometry and
// score semantics remain identical to the canonical one-block decode kernel.
struct DecodeCohortPushConstants : DecodeBlockPushConstants {
  std::uint32_t member_count;
  std::uint32_t query_member_stride;
  std::uint32_t output_member_stride;
  std::uint32_t candidate_key_member_stride;
  std::uint32_t candidate_value_member_stride;
};
static_assert(sizeof(DecodeCohortPushConstants) == 25 * sizeof(float));
struct FixedDecodeCohortPushConstants {
  DecodeCohortPushConstants base;
  std::uint32_t alignment_padding = 0;
  vk::DeviceAddress arguments = 0;
};
static_assert(sizeof(FixedDecodeCohortPushConstants) == 28 * sizeof(float));

// Both compiled numerical modes and their candidate writer share this ABI.
// A zero rotary dimension is derived only from absence of the typed layout.
struct CompiledDecodeCohortPushConstants : DecodeCohortPushConstants {
  std::uint32_t rotary_key_dim;
  std::uint32_t rotary_query_offset;
  std::uint32_t rotary_query_member_stride;
  union {
    std::uint32_t candidate_key_source_offset;
    std::uint32_t split_count;
  };
  union {
    std::uint32_t candidate_value_source_offset;
    std::uint32_t split_final_output_offset;
  };
  std::uint32_t query_rows;
  std::uint32_t parameter_offset = 0;
};
static_assert(sizeof(CompiledDecodeCohortPushConstants) == 32 * sizeof(float));

// Static recorded identity, not an invocation or workspace owner. Push words
// preserve the shader ABI's exact bits, including recorded capacity.
// Current operand extents and lifetime are validated by the invocation owner.
auto compiled_decode_compute_key(
    ComputationMode mode, VulkanActivationKernelBinding activation,
    const CompiledDecodeCohortPushConstants &push,
    const CompiledDecodeCohortPushConstants &writer_push,
    std::array<bool, 14> topology) noexcept {
  return std::make_tuple(mode, activation, topology,
                        std::bit_cast<std::array<std::uint32_t, 32>>(push),
                        std::bit_cast<std::array<std::uint32_t, 32>>(writer_push));
}

// Capacity is ordered separately inside this immutable geometry partition.
VulkanRecordedCommandKey compiled_attention_recording_encoding(
    ComputationMode mode, VulkanActivationKernelBinding activation,
    CompiledDecodeCohortPushConstants push,
    CompiledDecodeCohortPushConstants writer, std::array<bool, 14> topology) {
  // The actual encoded capacity is the ordered suffix of the cache key.
  push.token_count = 0;
  writer.token_count = 0;
  const auto [computation, storage, kernels, attention_words, writer_words] =
      compiled_decode_compute_key(mode, activation, push, writer, topology);
  using Field = VulkanRecordedCommandKey::Field;
  VulkanRecordedCommandKey encoding;
  encoding.append(Field::ComputationMode, static_cast<std::uint64_t>(computation));
  encoding.append(Field::InputStorage, static_cast<std::uint64_t>(storage.input));
  encoding.append(Field::OutputStorage, static_cast<std::uint64_t>(storage.output));
  encoding.append(Field::ActivationMode, static_cast<std::uint64_t>(storage.computation_mode));
  encoding.append(Field::InputBytes, storage.input_element_bytes);
  encoding.append(Field::OutputBytes, storage.output_element_bytes);
  for (const bool enabled : kernels)
    encoding.append(Field::AttentionTopology, enabled);
  encoding.append_bytes(Field::AttentionPush, std::as_bytes(std::span{attention_words}));
  encoding.append_bytes(Field::WriterPush, std::as_bytes(std::span{writer_words}));
  return encoding;
}

VulkanRecordedCommandKey ordinary_attention_recording_encoding(
    std::span<const SingleGpuRetainedFloat32CommandBinding> commands) {
  VulkanRecordedCommandKey encoding;
  encoding.append(VulkanRecordedCommandKey::Field::DispatchCount, commands.size());
  for (const auto &binding : commands)
    encoding.append_dispatch(binding.pipeline, binding.kernel, binding.kernel_revision,
                             binding.workgroups, binding.push_constants);
  return encoding;
}

// Matches paged_attention_compiled_prefill_tiled_fp32.comp.
constexpr std::size_t kLegacyCompiledPrefillRows = 32;
constexpr std::size_t kTiledPrefillQueryRows = 8;
constexpr std::size_t kTiledPrefillKeyRows = 8;
constexpr std::size_t kTiledPrefillHeadSize = 128;
constexpr std::size_t kTiledPrefillLanesPerRow = 32;
constexpr std::size_t kTiledPrefillLanesPerScore = 4;
constexpr std::size_t kTiledPrefillWorkgroupSize =
    kTiledPrefillQueryRows * kTiledPrefillLanesPerRow;
constexpr std::size_t kTiledPrefillSharedBytes =
    sizeof(float) * (2 * kTiledPrefillKeyRows * kTiledPrefillHeadSize +
                     kTiledPrefillQueryRows * (kTiledPrefillKeyRows + 3));

std::size_t tiled_prefill_row_groups(std::size_t rows) noexcept {
  return rows / kTiledPrefillQueryRows + (rows % kTiledPrefillQueryRows != 0);
}

constexpr std::size_t kDecodeCohortDescriptorCount = 67;
constexpr std::size_t kCompiledDecodeCohortDescriptorCount = 71;

// Matches compact_mla_attention_summary_fp32.comp. The generic reduction
// consumes its output unchanged, so compact MLA has no second summary algebra.
struct CompactMlaSummaryPushConstants {
  std::uint32_t latent_dim;
  std::uint32_t rotary_dim;
  std::uint32_t nope_dim;
  std::uint32_t value_dim;
  std::uint32_t token_count;
  std::uint32_t head;
  float score_scale;
  std::uint32_t query_offset;
  std::uint32_t rotary_query_offset;
  std::uint32_t latent_offset;
  std::uint32_t rotary_key_offset;
  std::uint32_t kv_b_offset;
  std::uint32_t latent_row_stride;
  std::uint32_t rotary_row_stride;
  std::uint32_t summary_offset;
  std::uint32_t kv_format;
};
static_assert(sizeof(CompactMlaSummaryPushConstants) == 16 * sizeof(float));
struct SealedCompactMlaSummaryPushConstants {
  CompactMlaSummaryPushConstants base;
  std::array<AttentionPointerWords, 6> addresses;
};
static_assert(sizeof(SealedCompactMlaSummaryPushConstants) == 112);

struct ReducePushConstants {
  std::uint32_t task_begin;
  std::uint32_t task_count;
  std::uint32_t value_dim;
  std::uint32_t summary_stride;
  std::uint32_t output_offset;
  std::uint32_t sink_offset;
  std::uint32_t has_sink;
  std::uint32_t query_head_count;
};
struct FixedReducePushConstants {
  ReducePushConstants base;
  std::array<AttentionPointerWords, 3> addresses;
};
static_assert(sizeof(FixedReducePushConstants) == 56);

PhysicalBridgeContract h2d(const Place &device, PhysicalMemoryKind memory) {
  return {PhysicalBridgeKind::HostToDevice,
          ServingExecutionDomain::Cpu,
          Place::local_cpu(),
          PhysicalMemoryKind::HostPageable,
          ServingExecutionDomain::Device,
          device,
          memory};
}

PhysicalBridgeContract d2h(const Place &device, PhysicalMemoryKind memory) {
  return {PhysicalBridgeKind::DeviceToHost,
          ServingExecutionDomain::Device,
          device,
          memory,
          ServingExecutionDomain::Cpu,
          Place::local_cpu(),
          PhysicalMemoryKind::HostPageable};
}

TensorHandle range_handle(const std::shared_ptr<TensorStorage> &storage,
                          std::size_t offset, std::size_t size) {
  const auto elements = checked::try_narrow<std::int64_t>(size / sizeof(float));
  if (size % sizeof(float) != 0 || !elements)
    throw std::length_error("paged attention range cannot represent F32");
  return TensorHandle(TensorDesc::f32({elements.value()}), storage, offset,
                      size);
}

PreparedVulkanTransfer
make_transfer(const std::shared_ptr<TensorStorage> &source,
              std::size_t source_offset,
              const std::shared_ptr<TensorStorage> &destination,
              std::size_t destination_offset, std::size_t size,
              const PhysicalBridgeContract &contract, std::uint64_t semantic,
              std::uint64_t operation) {
  const auto source_handle = range_handle(source, source_offset, size);
  const auto destination_handle =
      range_handle(destination, destination_offset, size);
  return PreparedVulkanTransfer::prepare(
      {{contract, make_exact_physical_storage_range(source_handle, 0, size),
        make_exact_physical_storage_range(destination_handle, 0, size)},
       source,
       destination,
       semantic,
       operation,
       nullptr});
}

// The last KV payload ends before the next aligned stride. Count the
// complete payloads the descriptor can actually address.
std::size_t addressable_kv_pages(std::size_t buffer_bytes, std::size_t offset,
                                 std::size_t stride, std::size_t payload) {
  if (!payload || stride < payload || offset >= buffer_bytes ||
      payload > buffer_bytes - offset)
    return 0;
  return 1 + (buffer_bytes - offset - payload) / stride;
}

vk::DescriptorBufferInfo descriptor(const VulkanDeviceBuffer &buffer,
                                    std::size_t offset, std::size_t size,
                                    const VulkanRuntime &runtime) {
  const auto alignment = static_cast<std::size_t>(
      runtime.capability_snapshot().min_storage_buffer_offset_alignment);
  const auto begin = alignment == 0 ? offset : offset - offset % alignment;
  const auto relative = offset - begin;
  const auto range = checked_add(relative, size, "descriptor range");
  if (range > runtime.capability_snapshot().single_storage_buffer_limit() ||
      begin > static_cast<std::size_t>(buffer.size()) ||
      range > static_cast<std::size_t>(buffer.size()) - begin)
    throw std::invalid_argument("paged attention descriptor range is invalid");
  return {buffer.buffer(), begin, range};
}

// A compiled invocation can change its validated view inside one legal
// descriptor window without changing the recorded descriptor set. Keep the
// exact descriptor when the requested view crosses a window boundary.
vk::DescriptorBufferInfo
compiled_window_descriptor(const VulkanDeviceBuffer &buffer, std::size_t offset,
                           std::size_t size, const VulkanRuntime &runtime) {
  const auto exact = descriptor(buffer, offset, size, runtime);
  const auto &limits = runtime.capability_snapshot();
  const auto alignment =
      std::max<std::size_t>(1, limits.min_storage_buffer_offset_alignment);
  // These recorded offsets are still uint32 byte-relative fields. Rebase a
  // view when needed without splitting its physical buffer into4-GiB arenas.
  const auto indexable = std::min<std::uint64_t>(
      limits.single_storage_buffer_limit(),
      std::numeric_limits<std::uint32_t>::max());
  const auto span = static_cast<std::size_t>(indexable) / alignment * alignment;
  if (!span)
    return exact;
  const auto begin = offset / span * span;
  const auto range =
      std::min(span, static_cast<std::size_t>(buffer.size()) - begin);
  if (offset - begin > range || size > range - (offset - begin))
    return exact;
  return {buffer.buffer(), begin, range};
}

vk::DescriptorBufferInfo summary_descriptor(const TensorStorage &storage,
                                            std::size_t offset,
                                            std::size_t size,
                                            const VulkanRuntime &runtime) {
  if (offset > storage.capacity_bytes() ||
      size > storage.capacity_bytes() - offset)
    throw std::out_of_range("paged attention summary exceeds its range");
  return descriptor(storage.vulkan_buffer(),
                    checked_add(storage.vulkan_base_offset_bytes(), offset,
                                "summary descriptor base"),
                    size, runtime);
}

vk::DescriptorBufferInfo
compiled_window_summary_descriptor(const TensorStorage &storage,
                                   std::size_t offset, std::size_t size,
                                   const VulkanRuntime &runtime) {
  (void)summary_descriptor(storage, offset, size, runtime);
  return compiled_window_descriptor(
      storage.vulkan_buffer(),
      checked_add(storage.vulkan_base_offset_bytes(), offset,
                  "compiled summary descriptor base"),
      size, runtime);
}

std::uint32_t descriptor_relative_elements(
    const vk::DescriptorBufferInfo &info, std::size_t absolute_element_offset,
    const char *name, std::size_t element_bytes = sizeof(float),
    std::size_t base_bytes = 0) {
  const auto absolute_bytes = checked_add(
      base_bytes, checked_mul(absolute_element_offset, element_bytes, name),
      name);
  const auto begin = static_cast<std::size_t>(info.offset);
  if (absolute_bytes < begin || (absolute_bytes - begin) % element_bytes != 0)
    throw std::invalid_argument(std::string("paged attention ") + name +
                                " descriptor offset is invalid: absolute=" +
                                std::to_string(absolute_bytes) + " begin=" +
                                std::to_string(begin));
  return u32((absolute_bytes - begin) / element_bytes, name);
}

// Resolve a selected view through its retained physical buffer. The descriptor
// metadata still supplies the checked range while native callers are migrated;
// no descriptor identity enters the current BDA member record.
AttentionPointerWords compiled_operand_address(
    const VulkanDeviceBuffer &buffer, const vk::DescriptorBufferInfo &selected,
    std::size_t relative_elements, std::size_t element_bytes, const char *name) {
  const auto relative = checked_mul(relative_elements, element_bytes, name);
  if (selected.buffer != buffer.buffer() || relative >= selected.range)
    throw std::invalid_argument(std::string("compiled attention ") + name +
                                " is outside its selected buffer range");
  // KV intervals are located in bytes but read as complete uint32 words.
  // Keep address units separate from the scalar access alignment.
  const auto access_bytes = element_bytes == 1 ? sizeof(std::uint32_t) : element_bytes;
  const VulkanBufferSlice slice{buffer.runtime()->place(), buffer,
      checked_add(static_cast<std::size_t>(selected.offset), relative, name), access_bytes};
  validate_vulkan_operand_slice(slice, buffer.runtime()->place(), access_bytes,
                                access_bytes, name);
  return std::bit_cast<AttentionPointerWords>(buffer.device_address() + slice.offset_bytes);
}

} // namespace

// Immutable attention computation shared by the common recording LRU.
// Current parameters and split workspace stay in the generation/cohort Impl;
// only query-free commands and pipelines travel with this type.
class SingleGpuAttentionRecording final {
  friend class SingleGpuCompiledDecodeAttention::Impl;
  friend class SingleGpuRetainedCommandCache;
  friend class SingleGpuCompiledDecodeAttention;
  friend class SingleGpuPagedAttentionAuthority;
  friend class PreparedSingleGpuPagedAttention;
  std::shared_ptr<VulkanRuntime> runtime;
  std::uint64_t command_generation = 0;
  CompiledDecodeCohortPushConstants push{};
  CompiledDecodeCohortPushConstants writer_push{};
  std::shared_ptr<const VulkanComputePipelineResources> pipeline;
  std::shared_ptr<const VulkanComputePipelineResources> split_reduce_pipeline;
  std::shared_ptr<const VulkanComputePipelineResources> write_pipeline;
  // Ordinary bodies share this same lookup, but retain the existing runtime
  // command lease and exact ordered dispatch bindings, never an invocation.
  std::vector<SingleGpuRetainedFloat32CommandBinding> ordinary_compute;
  std::vector<VulkanRetainedComputeCommand> ordinary_commands;
  std::vector<VulkanRetainedComputeCommand> compiled_commands;
  // Immutable handle views are captured before an enclosing primary acquires
  // its lane. Looking them up through the lease during replay would relock
  // that same pool lane; ownership remains with compiled_commands.
  std::vector<vk::CommandBuffer> compiled_handles;
  VulkanActivationKernelBinding activation;
  ComputationMode computation_mode = ComputationMode::Correctness;
  bool writes_candidate = true;
  bool recorded = false;
  bool cooperative_q10 = false;
  bool cooperative_q8 = false;
  bool cooperative_q8_split = false;
  bool intdot_q8 = false;
  bool intdot_q10 = false;
  bool intdot_split = false;
  bool llama_q8 = false;
  bool llama_q10 = false;
  bool scalar_tile = false;
  bool generic_split = false;
  bool tiled_prefill = false;
  bool matrix_prefill = false;
  bool indirect_parameters = false;

  std::array<bool, 14> compute_topology() const noexcept {
    return {writes_candidate, cooperative_q10, cooperative_q8,
            cooperative_q8_split, intdot_q8, intdot_q10, intdot_split,
            llama_q8, llama_q10, scalar_tile, generic_split, indirect_parameters,
            tiled_prefill, matrix_prefill};
  }

  auto compute_key() const noexcept {
    return compiled_decode_compute_key(
        computation_mode, activation, push, writer_push, compute_topology());
  }
};


class SingleGpuCompiledDecodeAttention::Impl {
public:
  std::mutex mutex;
  TensorHandle parameters;
  std::optional<VulkanBufferSlice> parameter_root;
  // Current header BDA and relative table word, published by the enclosing
  // primary. The immutable cached secondary never owns these invocation values.
  std::array<vk::DeviceAddress, 2> parameter_root_values{};
  std::shared_ptr<TensorStorage> split_scratch;
  explicit Impl(std::shared_ptr<SingleGpuAttentionRecording> selected = {})
      : recording(selected ? std::move(selected) : std::make_shared<SingleGpuAttentionRecording>()) {}
  std::shared_ptr<SingleGpuAttentionRecording> recording;

  auto compute_key() const noexcept { return recording->compute_key(); }
};

bool SingleGpuCompiledDecodeAttention::retire_workspace_if_idle(
    const TensorStorage *storage) noexcept {
  if (!impl_ || impl_.use_count() != 1 || !impl_->split_scratch ||
      (storage && impl_->split_scratch.get() != storage))
    return false;
  impl_.reset();
  return true;
}

void SingleGpuRetainedCommandCache::remember_attention(
    const AttentionRecording &record) {
  for (const auto &command : record->ordinary_commands)
    command->publish_simultaneous_compute_recording();
  for (const auto &command : record->compiled_commands)
    command->publish_simultaneous_compute_recording();
  record->runtime->instrumentation().retained_attention_cache_misses.fetch_add(
      1, std::memory_order_relaxed);
  const bool ordinary = !record->ordinary_commands.empty();
  const auto kind = ordinary ? RecordingKind::OrdinaryAttention
                             : RecordingKind::CompiledAttention;
  auto encoding = ordinary
      ? ordinary_attention_recording_encoding(record->ordinary_compute)
      : compiled_attention_recording_encoding(record->computation_mode, record->activation,
                                       record->push, record->writer_push,
                                       record->compute_topology());
  remember_entry(
      {{reinterpret_cast<std::uintptr_t>(record->runtime.get()), kind, std::move(encoding)},
       ordinary ? 0 : record->push.token_count},
      {record->runtime, 0, record});
}

SingleGpuCompiledDecodeAttention::SingleGpuCompiledDecodeAttention(
    std::shared_ptr<Cache> cache) noexcept : cache_(std::move(cache)) {}

std::size_t SingleGpuCompiledDecodeAttention::test_only_recording_cache_size(
    const std::shared_ptr<Cache> &cache) {
  if (!cache)
    return 0;
  return cache->test_only_entry_count();
}

std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache>
SingleGpuCompiledDecodeAttention::create_recording_cache(
    std::string diagnostic_name, std::size_t capacity) {
  return std::make_shared<Cache>(std::move(diagnostic_name), capacity);
}

void SingleGpuCompiledDecodeAttention::clear_recording_cache(
    const std::shared_ptr<Cache> &cache) {
  if (!cache)
    return;
  cache->clear();
}

bool SingleGpuCompiledDecodeAttention::covers_token_end(
    std::size_t token_end) const noexcept {
  return impl_ && impl_->recording->recorded && token_end <= impl_->recording->push.token_count;
}

SingleGpuCompiledDecodeAttention::PrimaryBinding
SingleGpuCompiledDecodeAttention::primary_binding() const noexcept {
  return impl_ && impl_->recording->recorded
             ? PrimaryBinding{impl_->recording->command_generation,
                              impl_->parameter_root_values}
             : PrimaryBinding{};
}

bool SingleGpuCompiledDecodeAttention::has_split_reduction() const noexcept {
  return impl_ && (impl_->recording->cooperative_q8_split ||
                  impl_->recording->intdot_split || impl_->recording->generic_split);
}

class PreparedSingleGpuPagedAttention::Impl {
public:
  enum class State { Prepared, Submitted, Completed, Cancelled };

  // One physical attention cohort reads request-local K/V pointers
  // while logical members retain independent transaction and publication
  // state. Compiled cohorts additionally own the preceding candidate writer;
  // both records settle under the same covering fence.
  struct DecodeCohort {
    std::mutex mutex;
    std::shared_ptr<VulkanRuntime> runtime;
    DecodeCohortPushConstants push{};
    std::optional<FixedDecodeCohortPushConstants> fixed_push;
    std::optional<VulkanBufferSlice> parameter_root;
    vk::DeviceAddress parameter_address = 0;
    std::shared_ptr<const VulkanComputePipelineResources> pipeline;
    vk::UniqueCommandPool command_pool;
    vk::UniqueCommandBuffer command_buffer;
    std::vector<vk::CommandBuffer> retained_compute;
    PreparedVulkanDispatch dispatch;
    PreparedVulkanDispatch candidate_write_dispatch;
    std::shared_ptr<SingleGpuCompiledDecodeAttention::Impl> compiled;
    bool writes_candidate = true;
    std::size_t members = 0;
    std::size_t pending_members = 0;
    std::size_t active_members = 0;
    bool physical_submitted = false;
  };

  std::vector<vk::CommandBuffer> retained_compute;

  explicit Impl(PreparedCpuFloat32PagedCachedAttention prepared)
      : cpu_authority(std::move(prepared)) {}
  Impl() = default;
  ~Impl() {
    if (state == State::Submitted || (state == State::Prepared && admitted))
      admitted_fault();
    if (state == State::Prepared)
      for (auto &dispatch : dispatches)
        dispatch.cancel_before_submission();
    if (state == State::Prepared && decode_cohort) {
      std::lock_guard lock(decode_cohort->mutex);
      if (!decode_cohort->active_members || decode_cohort->physical_submitted)
        admitted_fault();
      if (!--decode_cohort->active_members) {
        if (decode_cohort->compiled && decode_cohort->writes_candidate)
          decode_cohort->candidate_write_dispatch.cancel_before_submission();
        decode_cohort->dispatch.cancel_before_submission();
      }
    }
  }

  // Exactly one authority arm owns candidate visibility through completion.
  std::optional<PreparedCpuFloat32PagedCachedAttention> cpu_authority;
  std::optional<RequestPagedKvLayerAuthorization> gpu_authorization;
  std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
  PagedCachedAttentionAuthorityView view;
  std::shared_ptr<VulkanRuntime> runtime;
  SingleGpuPagedAttentionIdentity identity;
  std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> route;
  std::vector<PreparedVulkanTransfer> input_transfers;
  PreparedVulkanTransfer output_transfer;
  std::vector<PreparedVulkanDispatch> dispatches;
  struct SelectedReader {
    VulkanQwen4SparseKvBinding kv;
    std::vector<PreparedSingleGpuTransformerGemm> stages;
    std::vector<PreparedSingleGpuTransformerGemm *> stage_views;
    std::vector<VulkanRetainedComputeCommand> secondaries;
    std::vector<vk::CommandBuffer> handles;
    VulkanQueueCompletionAuthority completion;
  };
  std::optional<SelectedReader> selected_reader;
  std::vector<SummaryPushConstants> summary_push;
  std::vector<SealedSummaryPushConstants> sealed_summary_push;
  std::vector<SealedCompactMlaSummaryPushConstants> sealed_compact_summary_push;
  bool sealed_summary = false;
  bool sealed_compact_summary = false;
  std::optional<KvBlockFormat> block_format;
  std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers;
  std::optional<DecodeBlockPushConstants> decode_block_push;
  std::optional<FixedDecodeBlockPushConstants> fixed_decode_block_push;
  // Retained programs bind the complete request allocation. Visibility is a
  // layer constant; the shared generation record contains the full prefix.
  std::uint32_t compiled_sliding_window = 0;
  std::optional<std::size_t> compiled_rotary_dim;
  std::vector<CompactMlaSummaryPushConstants> compact_summary_push;
  std::vector<ReducePushConstants> reduce_push;
  std::vector<FixedReducePushConstants> fixed_reduce_push;
  std::optional<VulkanBufferSlice> invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;
  // Nonzero only for current-frame summary recording. Empty grid slots own no
  // page; relative page/tile coordinates follow this fixed per-head capacity.
  std::size_t summary_capacity_pages = 0;
  std::size_t summary_token_tiles = 0;
  std::optional<VulkanKvRequestReservation::TokenPlaneBinding> compiled_kv_planes;
  struct ResidentTileBinding {
    int token_begin;
    std::size_t key_offset_bytes, value_offset_bytes;
    std::size_t key_size_bytes, value_size_bytes;
    bool operator==(const ResidentTileBinding &) const = default;
  };
  std::optional<VulkanKvRequestReservation::TokenPlaneBinding> resident_kv_planes;
  int resident_kv_token_begin = 0;
  std::optional<VulkanKvRequestReservation::TokenPlaneBinding> summary_kv_planes;
  int summary_kv_token_begin = 0;
  // Noncausal tiles use exact intervals selected by the common mask planner.
  bool explicit_noncausal_tiles = false;
  // Resident attention records one dispatch per row/tile and one reduction
  // per row. Each entry identifies the head-zero task whose retained page and
  // logical range are shared by the dispatch's independent head invocations.
  std::vector<std::size_t> summary_task_indices;
  std::vector<std::uint32_t> summary_row_counts;
  std::vector<std::pair<std::size_t, std::size_t>> unit_tasks;
  struct SummaryPass {
    std::size_t summary_end;
    std::size_t reduction_end;
  };
  std::vector<SummaryPass> summary_passes;
  std::shared_ptr<TensorStorage> query_device;
  std::shared_ptr<TensorStorage> rotary_query_device;
  std::shared_ptr<TensorStorage> kv_b_device;
  std::shared_ptr<TensorStorage> key_device;
  std::shared_ptr<TensorStorage> value_device;
  // Explicit tiles derive offsets from the retained plane roots. Canvas
  // entries use the read-only input tensors.
  std::vector<std::shared_ptr<TensorStorage>> task_key_devices;
  std::vector<std::shared_ptr<TensorStorage>> task_value_devices;
  std::vector<std::optional<ResidentTileBinding>> task_kv_tiles;
  std::vector<std::size_t> task_key_offsets;
  std::vector<std::size_t> task_value_offsets;
  std::shared_ptr<TensorStorage> sink_device;
  std::shared_ptr<TensorStorage> summary_device;
  bool uses_execution_summary_workspace = false;
  // Keep the canonical inputs, with their one-shot authorization held only in
  // gpu_authorization. Unsubmitted relocation rebuilds through the same
  // constructor, including task-page roots; no second binding algorithm lives
  // here. The spec's row vector is moved, not copied into another task plan.
  using ResidentSource = std::variant<SingleGpuResidentPagedAttentionSpec,
                                     SingleGpuResidentCompactMlaAttentionSpec>;
  std::optional<ResidentSource> resident_source;
  SingleGpuPagedAttentionLimits resident_limits;
  vk::DeviceAddress prepared_summary_address = 0;
  std::uint64_t prepared_placement_generation = 0;

  void retain_resident_source(ResidentSource source,
                             const SingleGpuPagedAttentionLimits &limits) {
    resident_source.emplace(std::move(source));
    resident_limits = limits;
    prepared_summary_address = summary_device->vulkan_buffer().device_address() +
                               summary_device->vulkan_base_offset_bytes();
    prepared_placement_generation = gpu_reservation->placement_generation(layer);
  }
  std::shared_ptr<TensorStorage> output_device;
  std::shared_ptr<const VulkanComputePipelineResources> summary_pipeline;
  std::shared_ptr<const VulkanComputePipelineResources> reduce_pipeline;
  // The one-block decode fallback shares immutable shader/layout/pipeline
  // resources through the runtime. Its writable descriptor lease is acquired
  // only if individual encoding is actually needed; a formed graph cohort
  // binds its own physical descriptor array instead.
  std::shared_ptr<const VulkanComputePipelineResources> decode_block_pipeline;
  // Descriptor sets must be destroyed before their pool. Members are
  // destroyed in reverse declaration order.
  vk::UniqueCommandPool command_pool;
  vk::UniqueCommandBuffer command_buffer;
  vk::UniqueFence fence;
  VulkanCommandBufferLease committed_command;
  VulkanFenceLease committed_fence;
  std::size_t logical_begin = 0;
  RequestId request;
  std::uint64_t transaction = 0;
  int layer = -1;
  std::size_t query_rows = 0;
  std::size_t query_base_offset = 0;
  std::size_t rotary_query_base_offset = 0;
  std::size_t kv_b_base_offset = 0;
  std::size_t compact_nope_dim = 0;
  std::size_t compact_rope_dim = 0;
  std::size_t output_base_offset = 0;
  std::size_t sink_base_offset = 0;
  TensorHandle output_handle;
  VulkanQueueSubmissionIdentity queue_submission;
  bool head_batched = false;
  bool batch_prefill_rows = false;
  bool fused_summary = false;
  VulkanActivationKernelBinding activation;
  ComputationMode computation_mode = ComputationMode::Correctness;
  bool decode_block = false;
  bool evaluation_owned_command = false;
  bool decode_cohort_dispatch_deferred = false;
  std::shared_ptr<DecodeCohort> decode_cohort;
  std::size_t decode_cohort_index = 0;
  bool admitted = false;
  State state = State::Prepared;
};

namespace {

// Diagnostic-only range validation uses the invocation's actual reduction or
// split layout. The lease's logical extent can be smaller than its physical
// arena; checking only the Vulkan buffer would miss neighboring-allocation IO.
void check_attention_workspace_range(
    const PreparedSingleGpuPagedAttention::Impl &p,
    const std::shared_ptr<TensorStorage> &storage, std::size_t required,
    std::size_t members) {
  const auto available = storage ? storage->capacity_bytes() : 0;
  const auto offset = storage ? storage->vulkan_base_offset_bytes() : 0;
  const auto backing = storage ? storage->vulkan_buffer().size() : 0;
  if (storage && required <= available && offset <= backing &&
      available <= backing - offset)
    return;
  // Chat redirects this common native diagnostic stream to --log before
  // constructing workers. Keep fatal details at every log level and flush
  // through the existing fatal reporter; do not add a second logging owner.
  const std::array<ProcessFatalContextValue, 10> detail{{
      {"request", p.request.value},
      {"epoch", p.identity.request_epoch},
      {"layer", static_cast<std::uint64_t>(p.layer)},
      {"rows", p.query_rows},
      {"token_begin", p.logical_begin},
      {"cohort_members", members},
      {"required_bytes", required},
      {"available_bytes", available},
      {"offset", offset},
      {"backing_bytes", backing}}};
  process_fatal_invariant_with_context("attention-workspace capacity mismatch", detail);
}

// Reduction spans are the shader's actual reads, including head batching and
// row offsets. No alternate request-capacity estimator is introduced here.
void check_attention_summary_workspace(
    const PreparedSingleGpuPagedAttention::Impl &p) {
  if (!attention_workspace_checks.load(std::memory_order_relaxed) ||
      p.decode_block)
    return;
  std::size_t required = 0;
  for (const auto &push : p.reduce_push) {
    const auto end = checked_add(push.task_begin,
        checked_mul(push.task_count, push.query_head_count,
                    "checked attention reduction heads"),
        "checked attention reduction end");
    required = std::max(required,
        float32_bytes(checked_mul(end, push.summary_stride,
                                  "checked attention summary span"),
                      "checked attention summary bytes"));
  }
  if (required)
    check_attention_workspace_range(p, p.summary_device, required, 1);
}

// Initial recording and composition replay publish the same prepared ABI.
// Both ordinary and compact MLA summaries consume prepared BDA operands.
void push_summary_constants(PreparedSingleGpuPagedAttention::Impl &p,
                            vk::CommandBuffer command, std::size_t index) {
  const auto push = [&](const auto &value) {
    command.pushConstants(p.summary_pipeline->pipeline_layout(),
                          vk::ShaderStageFlagBits::eCompute, 0, sizeof(value),
                          &value);
  };
  if (p.sealed_compact_summary)
    push(p.sealed_compact_summary_push.at(index));
  else
    push(p.sealed_summary_push.at(index));
}

// Describe the existing planner's page-local tile independently of the current
// visible beginning/end. The frame carries the first page's logical origin;
// the command keeps only relative page, query row and within-page ordinal.
std::array<std::uint32_t, 4> summary_invocation_tile(
    const PreparedSingleGpuPagedAttention::Impl &p,
    const CpuFloat32PagedCachedAttentionConfig &config,
    const PagedCachedAttentionTask &task, std::size_t index) {
  if (p.summary_token_tiles)
    return {u32(task.query_row, "summary query row"), 0,
            u32(index % p.summary_token_tiles, "summary tile ordinal"), 0};
  if (p.summary_capacity_pages) {
    const auto page_tokens = p.gpu_reservation->config().tokens_per_page;
    const auto tiles = (static_cast<std::size_t>(page_tokens) + config.tile_tokens - 1) /
                       config.tile_tokens;
    const auto ordinal = index % (p.summary_capacity_pages * tiles);
    return {u32(task.query_row, "summary query row"),
            u32(ordinal / tiles, "summary relative page"),
            u32(ordinal % tiles, "summary tile ordinal"), 0};
  }
  const auto &tile_binding = *p.task_kv_tiles[index];
  const auto page_tokens = p.gpu_reservation->config().tokens_per_page;
  const int page_begin = tile_binding.token_begin;
  const int first = p.resident_kv_token_begin;
  if (p.explicit_noncausal_tiles)
    return {u32(task.query_row, "summary query row"),
            u32((page_begin - first) / page_tokens,
                "image summary relative page"), 0, 0};
  const auto end = p.gpu_authorization->candidate_begin() + task.query_row + 1;
  const auto begin = config.sliding_window ? std::max(0, end - config.sliding_window) : 0;
  const auto first_tile = std::max(begin, page_begin);
  if (page_begin < first ||
      (page_begin - first) % page_tokens ||
      task.logical_begin < first_tile ||
      (task.logical_begin - first_tile) % config.tile_tokens)
    throw std::logic_error("summary invocation tile differs from planner geometry");
  return {u32(task.query_row, "summary query row"),
          u32((page_begin - first) / page_tokens, "summary relative page"),
          u32((task.logical_begin - first_tile) / config.tile_tokens, "summary tile ordinal"),
          u32(task.logical_begin - page_begin, "summary visible page offset")};
}

// Bind visibility tiles inside the retained latent and rotary planes.
void record_compact_mla_summary(PreparedSingleGpuPagedAttention::Impl &p,
                                vk::CommandBuffer command, std::size_t index,
                                std::optional<AttentionPointerWords> frame,
                                const CpuFloat32PagedCachedAttentionConfig *config,
                                const PagedCachedAttentionTask *task) {
  auto &push = p.compact_summary_push[index];
  const auto latent_entry_words = p.block_format
      ? kv_page_byte_layout(1, 1, static_cast<int>(push.latent_dim), 0,
                            p.block_format, sizeof(float)).payload_bytes /
            sizeof(float)
      : static_cast<std::size_t>(push.latent_dim);
  const auto latent_elements =
      checked_add(checked_mul(static_cast<std::size_t>(std::max(1u, push.token_count) - 1),
                              push.latent_row_stride, "compact latent stride"),
                  latent_entry_words, "compact latent descriptor");
  const auto rotary_elements =
      checked_add(checked_mul(static_cast<std::size_t>(std::max(1u, push.token_count) - 1),
                              push.rotary_row_stride, "compact rotary stride"),
                  push.rotary_dim, "compact rotary descriptor");
  const auto head_weight_elements = checked_mul(
      checked_add(p.compact_nope_dim, static_cast<std::size_t>(push.value_dim),
                  "compact KV-B head width"),
      push.latent_dim, "compact KV-B head descriptor");
  const auto weight_offset = checked_add(
      push.kv_b_offset,
      checked_mul(push.head, head_weight_elements, "compact KV-B head offset"),
      "compact KV-B head offset");
  if (p.sealed_compact_summary) {
    const auto sealed_address = [&](const char *role,
                                    const VulkanBufferSlice &slice) {
      try {
        return attention_operand_address(slice, sizeof(float));
      } catch (const std::invalid_argument &error) {
        throw std::invalid_argument(std::string("sealed compact ") + role +
                                    ": " + error.what());
      }
    };
    if (!p.summary_kv_planes || !task)
      admitted_fault();
    SealedCompactMlaSummaryPushConstants fixed_push{push,
        {{{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}}}};
    if (frame) {
      const auto tile = summary_invocation_tile(p, *config, *task, index);
      fixed_push.addresses[0] = *frame;
      fixed_push.base.score_scale = 0.0f;
      (void)sealed_address("KV-B weight",
          {p.runtime->place(), p.kv_b_device->vulkan_buffer(),
           float32_bytes(weight_offset, "sealed compact KV-B offset"),
           float32_bytes(head_weight_elements, "sealed compact KV-B span")});
      fixed_push.addresses[5] = {tile[0], tile[2]};
      fixed_push.base.query_offset = push.query_offset - p.query_base_offset;
      fixed_push.base.rotary_query_offset =
          push.rotary_query_offset - p.rotary_query_base_offset;
      fixed_push.base.latent_offset = fixed_push.base.rotary_key_offset = 0;
      fixed_push.base.kv_b_offset = u32(weight_offset - p.kv_b_base_offset,
                                        "compact relative KV-B offset");
      fixed_push.base.head = 0;
      fixed_push.base.token_count = u32(config->tile_tokens, "compact tile capacity");
    } else {
      if (task->logical_begin < p.summary_kv_token_begin)
        throw std::logic_error("compact MLA tile starts outside its retained KV interval");
      const auto first = static_cast<std::size_t>(task->logical_begin - p.summary_kv_token_begin);
      const auto tile_slice = [&](const VulkanBufferSlice &plane, std::size_t row_words,
                                  std::size_t tile_words) {
        const auto offset = float32_bytes(checked_mul(first, row_words, "compact tile offset"),
                                          "compact tile offset");
        const auto bytes = float32_bytes(tile_words, "compact tile extent");
        if (offset > plane.size_bytes || bytes > plane.size_bytes - offset)
          throw std::invalid_argument("compact MLA tile exceeds its retained KV interval");
        return VulkanBufferSlice{plane.place, plane.buffer,
                                 checked_add(plane.offset_bytes, offset, "compact tile address"),
                                 bytes};
      };
      fixed_push = SealedCompactMlaSummaryPushConstants{
          push,
          {sealed_address("query",
               {p.runtime->place(), p.query_device->vulkan_buffer(),
                float32_bytes(push.query_offset, "sealed compact query offset"),
                float32_bytes(push.nope_dim, "sealed compact query span")}),
           sealed_address("rotary query",
               {p.runtime->place(), p.rotary_query_device->vulkan_buffer(),
                float32_bytes(push.rotary_query_offset,
                      "sealed compact rotary query offset"),
                float32_bytes(push.rotary_dim, "sealed compact rotary query span")}),
           sealed_address("latent KV", tile_slice(p.summary_kv_planes->keys,
                                                   push.latent_row_stride, latent_elements)),
           sealed_address("rotary KV", tile_slice(p.summary_kv_planes->values,
                                                   push.rotary_row_stride, rotary_elements)),
           sealed_address("KV-B weight",
               {p.runtime->place(), p.kv_b_device->vulkan_buffer(),
                float32_bytes(weight_offset, "sealed compact KV-B offset"),
                float32_bytes(head_weight_elements, "sealed compact KV-B span")}),
           sealed_address("summary",
               {p.runtime->place(), p.summary_device->vulkan_buffer(),
                checked_add(p.summary_device->vulkan_base_offset_bytes(),
                            float32_bytes(push.summary_offset,
                                  "sealed compact summary offset"),
                            "sealed compact summary offset"),
                float32_bytes(checked_add(2, push.value_dim,
                                  "sealed compact summary span"),
                      "sealed compact summary span")})}};
      fixed_push.base.query_offset = fixed_push.base.rotary_query_offset =
          fixed_push.base.rotary_key_offset = fixed_push.base.kv_b_offset =
              fixed_push.base.summary_offset = fixed_push.base.head =
                  fixed_push.base.latent_offset = 0;
    }
    p.sealed_compact_summary_push.push_back(fixed_push);
    push_summary_constants(p, command, index);
    p.dispatches[index].encode(command);
    return;
  }

  admitted_fault();
}

// Prepares the one-block decode BDA operands independently of command ownership.
// Evaluation graphs encode the same prepared dispatch in their covering command.
void prepare_decode_block_resources(PreparedSingleGpuPagedAttention::Impl &p) {
  if (p.decode_block_pipeline)
    admitted_fault();
  auto &push = *p.decode_block_push;
  const auto heads = static_cast<std::size_t>(push.query_head_count);
  const auto kv_heads = static_cast<std::size_t>(push.kv_head_count);
  const auto last_absolute =
      checked_add(static_cast<std::size_t>(push.first_page_token),
                  static_cast<std::size_t>(push.token_count - 1),
                  "decode block last token");
  const auto last_page = last_absolute / push.tokens_per_page;
  const auto last_page_token = last_absolute % push.tokens_per_page;
  const auto key_elements =
      checked_add(checked_add(checked_mul(last_page, push.key_page_stride,
                                          "decode key page span"),
                              checked_mul(last_page_token, push.key_row_stride,
                                          "decode key row span"),
                              "decode key span"),
                  checked_mul(kv_heads, push.key_dim, "decode key heads"),
                  "decode key span");
  const auto value_elements = checked_add(
      checked_add(checked_mul(last_page, push.value_page_stride,
                              "decode value page span"),
                  checked_mul(last_page_token, push.value_row_stride,
                              "decode value row span"),
                  "decode value span"),
      checked_mul(kv_heads, push.value_dim, "decode value heads"),
      "decode value span");
  const VulkanDeviceBuffer &sink = p.sink_device
                                       ? p.sink_device->vulkan_buffer()
                                       : p.output_device->vulkan_buffer();
  if (!p.sink_device)
    push.sink_offset = push.output_offset;
  {
    const auto address = [&](const VulkanDeviceBuffer &buffer,
                             std::size_t offset_elements,
                             std::size_t element_count) {
      const VulkanBufferSlice slice{
          p.runtime->place(), buffer,
          float32_bytes(offset_elements, "fixed decode offset"),
          float32_bytes(element_count, "fixed decode range")};
      validate_vulkan_operand_slice(slice, p.runtime->place(), slice.size_bytes,
                                    sizeof(float), "invalid decode operand");
      return buffer.device_address() + slice.offset_bytes;
    };
    p.fixed_decode_block_push.emplace(FixedDecodeBlockPushConstants{
        push,
        {address(p.query_device->vulkan_buffer(), push.query_offset,
                 checked_mul(heads, push.key_dim, "decode queries")),
         address(p.task_key_devices.front()->vulkan_buffer(), push.key_offset,
                 key_elements),
         address(p.task_value_devices.front()->vulkan_buffer(),
                 push.value_offset, value_elements),
         address(p.output_device->vulkan_buffer(), push.output_offset,
                 checked_mul(heads, push.value_dim, "decode output")),
         address(sink, push.sink_offset,
                 p.sink_device ? heads
                               : checked_mul(heads, push.value_dim,
                                             "decode sink alias"))}});
    auto &fixed = *p.fixed_decode_block_push;
    fixed.base.query_offset = fixed.base.key_offset =
        fixed.base.value_offset = fixed.base.output_offset =
            fixed.base.sink_offset = 0;
    if (p.invocation_arguments) {
      // Reuse the caller's current attention frame. Individual fallback reads
      // these roots under the same covering completion as grouped attention.
      // Five complete pointers followed by the current visibility and score.
      validate_invocation_argument_bank(*p.invocation_arguments, p.runtime, 7);
      std::memcpy(p.invocation_arguments->buffer.persistent_mapped_data() +
                      p.invocation_arguments->offset_bytes,
                  fixed.addresses.data(), sizeof(fixed.addresses));
      const std::array parameters{
          push.token_count, push.first_page_token,
          std::bit_cast<std::uint32_t>(push.score_scale),
          std::bit_cast<std::uint32_t>(push.score_transform_parameter)};
      write_invocation_scalar_words(*p.invocation_arguments, fixed.addresses.size(),
                                    parameters);
      fixed.base.token_count = fixed.base.first_page_token = 0;
      fixed.base.score_scale = fixed.base.score_transform_parameter = 0.0f;
      const auto &root = p.invocation_root ? *p.invocation_root : *p.invocation_arguments;
      fixed.addresses[0] = root.buffer.device_address() + root.offset_bytes;
      std::fill(fixed.addresses.begin() + 1, fixed.addresses.end(),
                vk::DeviceAddress{0});
    }
    const std::array specialization{
        VulkanComputeSpecializationConstant(11, p.invocation_arguments ? 1u : 0u),
        VulkanComputeSpecializationConstant(12, p.invocation_root ? 1u : 0u)};
    p.decode_block_pipeline = p.runtime->acquire_compute_pipeline(
        vulkan_kernel_identity(VulkanKernelId::PagedKvDecodeBlockFloat32),
        VulkanComputePipelineVariant::FixedDirectActivationBegin,
        kPagedAttentionDecodeBlockFixedFp32Spv, 0,
        sizeof(FixedDecodeBlockPushConstants), 0, specialization);
    return;
  }
}

// One owner prepares the canonical individual dispatch, either during ordinary
// admission or only when a deferred cohort cannot be formed. Successful
// compiled composition keeps the individual dispatch absent.
void prepare_decode_block_dispatch(PreparedSingleGpuPagedAttention::Impl &p) {
  // The individual cold alternative has a Float32-only shader ABI. Reduced
  // sources belong to the typed compiled cohort and cannot fall through here.
  if (p.activation.input_element_bytes != sizeof(float))
    throw std::invalid_argument("reduced attention requires a compiled cohort");
  if (!p.decode_block_push || !p.dispatches.empty())
    admitted_fault();
  if (p.compiled_rotary_dim || p.query_rows != 1)
    process_fatal_invariant("attention layout requires its compiled cohort");
  const auto &push = *p.decode_block_push;
  VulkanDispatchCorrelation correlation;
  correlation.command_generation = p.runtime->next_command_generation();
  correlation.request_identity = p.request.value;
  correlation.operation_identity = p.identity.operation;
  correlation.request_epoch = p.identity.request_epoch;
  correlation.physical_claim_identity = p.transaction;
  correlation.packed_rows = 1;
  correlation.logical_range_begin = p.logical_begin;
  correlation.logical_range_end = checked_add(p.logical_begin, push.token_count,
                                              "decode block logical range");
  PreparedVulkanDispatch dispatch;
  if (prepare_vulkan_dispatch(
          p.runtime,
          vulkan_kernel_identity(VulkanKernelId::PagedKvDecodeBlockFloat32),
          {push.query_head_count, 1, 1}, correlation,
          dispatch) != VulkanDispatchPrepareStatus::Prepared)
    throw std::length_error("paged attention query capacity exhausted");
  dispatch.set_transformer_stage(VulkanTransformerStage::FusedAttention);
  p.dispatches.push_back(std::move(dispatch));
  p.decode_cohort_dispatch_deferred = false;
}

void bind_decode_block(PreparedSingleGpuPagedAttention::Impl &p,
                       vk::CommandBuffer command) {
  if (p.decode_cohort_dispatch_deferred)
    prepare_decode_block_dispatch(p);
  if (!p.decode_block_pipeline)
    prepare_decode_block_resources(p);
  if (!p.fixed_decode_block_push)
    admitted_fault();
  command.bindPipeline(vk::PipelineBindPoint::eCompute,
                       p.decode_block_pipeline->pipeline());
  command.pushConstants(p.decode_block_pipeline->pipeline_layout(),
                        vk::ShaderStageFlagBits::eCompute, 0,
                        sizeof(FixedDecodeBlockPushConstants),
                        &*p.fixed_decode_block_push);
}

void encode_decode_block(PreparedSingleGpuPagedAttention::Impl &p,
                         vk::CommandBuffer command) {
  bind_decode_block(p, command);
  if (p.dispatches.front().has_encoding())
    p.dispatches.front().replay(command);
  else
    p.dispatches.front().encode(command);
}

// The primary selects this invocation's frame immediately before its reader.
// Cached secondary bodies contain only the stable root, never this frame BDA.
void publish_attention_frame(PreparedSingleGpuPagedAttention::Impl &p,
                             vk::CommandBuffer command) {
  if (!p.invocation_root)
    return;
  const std::array address{p.invocation_arguments->buffer.device_address() +
                           p.invocation_arguments->offset_bytes};
  record_vulkan_invocation_roots(
      command, *p.invocation_root, std::as_bytes(std::span(address)));
}

// Summary dispatches only need the current block's range. Each reduction
// publishes the final context before that range can be written again. The
// same primary ordering applies to direct and retained secondary dispatches.
template <class RecordSummary, class RecordReduction>
void record_attention_summary_passes(
    const PreparedSingleGpuPagedAttention::Impl &p, vk::CommandBuffer command,
    RecordSummary record_summary, RecordReduction record_reduction) {
  const auto compute = vk::PipelineStageFlagBits::eComputeShader;
  const auto read = vk::AccessFlagBits::eShaderRead;
  const auto write = vk::AccessFlagBits::eShaderWrite;
  const vk::MemoryBarrier ready(write, read);
  const vk::MemoryBarrier reusable(read | write, write);
  std::size_t summary = 0;
  std::size_t reduction = 0;
  for (const auto &pass : p.summary_passes) {
    if (summary)
      command.pipelineBarrier(compute, compute, {}, 1, &reusable, 0, nullptr, 0, nullptr);
    if (p.retained_compute.empty())
      command.bindPipeline(vk::PipelineBindPoint::eCompute, p.summary_pipeline->pipeline());
    for (; summary < pass.summary_end; ++summary)
      record_summary(summary);
    command.pipelineBarrier(compute, compute, {}, 1, &ready, 0, nullptr, 0, nullptr);
    if (p.retained_compute.empty())
      command.bindPipeline(vk::PipelineBindPoint::eCompute, p.reduce_pipeline->pipeline());
    for (; reduction < pass.reduction_end; ++reduction)
      record_reduction(reduction);
  }
}

void record_attention_commands(
    PreparedSingleGpuPagedAttention::Impl &p,
    const CpuFloat32PagedCachedAttentionConfig *config = nullptr,
    std::span<const PagedCachedAttentionTask> tasks = {}) {
  check_attention_summary_workspace(p);
  std::optional<VulkanCommandPoolLaneAccess> pool_access;
  if (p.committed_command) {
    pool_access.emplace(p.committed_command.acquire_host_access());
    pool_access->reset_command_buffer();
  }
  const auto command = pool_access ? pool_access->command_buffer() : *p.command_buffer;
  p.sealed_summary_push.clear();
  if (p.sealed_summary)
    p.sealed_summary_push.reserve(p.summary_push.size());
  p.sealed_compact_summary_push.clear();
  if (p.sealed_compact_summary)
    p.sealed_compact_summary_push.reserve(p.compact_summary_push.size());
  p.fixed_reduce_push.clear();
  p.fixed_reduce_push.reserve(p.reduce_push.size());
  command.begin(vk::CommandBufferBeginInfo(
      vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
  publish_attention_frame(p, command);
  // Candidate copies and a composed Q projection are both valid producers.
  // Publish either write class before the attention shader reads its inputs.
  auto source_access = vk::AccessFlagBits::eTransferWrite |
                       vk::AccessFlagBits::eShaderWrite;
  vk::AccessFlags destination_access = vk::AccessFlagBits::eShaderRead;
  if (p.uses_execution_summary_workspace) {
    // A summary/reduction pair uses the same scratch as preceding pairs on
    // this compute queue. Its first writer must follow every prior use.
    source_access |= vk::AccessFlagBits::eShaderRead;
    destination_access |= vk::AccessFlagBits::eShaderWrite;
  }
  const vk::MemoryBarrier input_barrier(source_access, destination_access);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                              vk::PipelineStageFlagBits::eComputeShader,
                          vk::PipelineStageFlagBits::eComputeShader, {}, 1,
                          &input_barrier, 0, nullptr, 0, nullptr);
  if (p.decode_block) {
    encode_decode_block(p, command);
    vk::MemoryBarrier output_barrier(vk::AccessFlagBits::eShaderWrite,
                                     vk::AccessFlagBits::eTransferRead |
                                         vk::AccessFlagBits::eShaderRead);
    command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eTransfer |
                                vk::PipelineStageFlagBits::eComputeShader,
                            {}, 1, &output_barrier, 0, nullptr, 0, nullptr);
    command.end();
    return;
  }
  std::optional<AttentionPointerWords> reduction_frame;
  std::optional<std::array<AttentionPointerWords, 7>> current_roots;
  if (p.fixed_buffers && p.invocation_arguments) {
    // All row reductions read one current set of base pointers. The existing
    // summary lease and request slot remain live through the covering fence.
    validate_invocation_argument_bank(*p.invocation_arguments, p.runtime,
        kSingleGpuSummaryArgumentBytes / sizeof(vk::DeviceAddress));
    const auto &summary = *p.summary_device;
    const auto &sink = p.sink_device ? *p.sink_device : summary;
    const auto &planes = p.summary_kv_planes ? *p.summary_kv_planes : *p.resident_kv_planes;
    const std::array roots{
        attention_operand_address(
            {p.runtime->place(), summary.vulkan_buffer(),
             summary.vulkan_base_offset_bytes(), summary.capacity_bytes()},
            sizeof(float)),
        attention_operand_address(
            {p.runtime->place(), p.output_device->vulkan_buffer(),
             float32_bytes(p.output_base_offset, "reduction output root"),
             p.output_handle.desc().byte_size},
            sizeof(float)),
        attention_operand_address(
            {p.runtime->place(), sink.vulkan_buffer(),
             p.sink_device ? float32_bytes(p.sink_base_offset, "reduction sink root")
                           : summary.vulkan_base_offset_bytes(),
             sizeof(float)},
            sizeof(float)),
        attention_operand_address(
            {p.runtime->place(), p.query_device->vulkan_buffer(),
             checked_mul(p.query_base_offset, p.activation.input_element_bytes,
                         "attention query root"), p.activation.input_element_bytes},
            p.activation.input_element_bytes),
        attention_operand_address(
            {p.runtime->place(),
             (p.rotary_query_device ? p.rotary_query_device : p.query_device)
                 ->vulkan_buffer(),
             checked_mul(p.rotary_query_device ? p.rotary_query_base_offset
                                              : p.query_base_offset,
                         p.activation.input_element_bytes, "attention rotary root"),
             p.activation.input_element_bytes},
            p.activation.input_element_bytes),
        attention_operand_address(planes.keys, sizeof(float)),
        attention_operand_address(planes.values, sizeof(float))};
    current_roots = roots;
    if (p.compact_summary_push.empty()) {
      std::memcpy(p.invocation_arguments->buffer.persistent_mapped_data() +
                      p.invocation_arguments->offset_bytes, roots.data(), sizeof(roots));
    } else {
      const auto weight_root = attention_operand_address(
          {p.runtime->place(), p.kv_b_device->vulkan_buffer(),
           float32_bytes(p.kv_b_base_offset, "compact KV-B root"), sizeof(float)},
          sizeof(float));
      const std::array compact_roots{roots[0], roots[1], roots[2], roots[3],
                                     roots[4], weight_root, roots[6], roots[5]};
      std::memcpy(p.invocation_arguments->buffer.persistent_mapped_data() +
                      p.invocation_arguments->offset_bytes, compact_roots.data(),
                  sizeof(compact_roots));
    }
    // A bounded scalar suffix follows the eight pointer slots (the ordinary
    // reader leaves metadata port 7 unused). No task-sized argument array.
    const int first_resident_token = p.summary_kv_planes ? p.summary_kv_token_begin
                                                         : p.resident_kv_token_begin;
    const std::array<std::uint32_t, 5> current_parameters{
        u32(p.gpu_authorization->candidate_begin(), "summary candidate begin"),
        u32(config->sliding_window, "summary sliding window"),
        u32(first_resident_token, "summary first resident token"),
        std::bit_cast<std::uint32_t>(config->score_scale),
        std::bit_cast<std::uint32_t>(config->score_transform_param)};
    write_invocation_scalar_words(*p.invocation_arguments, 8, current_parameters);
    reduction_frame = attention_operand_address(
        p.invocation_root ? *p.invocation_root : *p.invocation_arguments,
        sizeof(std::uint32_t));
  }
  const auto summary_count = p.compact_summary_push.empty()
                                 ? p.summary_push.size()
                                 : p.compact_summary_push.size();
  const auto record_summary = [&](std::size_t i) {
    if (!p.compact_summary_push.empty()) {
      record_compact_mla_summary(p, command, i, reduction_frame, config,
                                 tasks.empty() ? nullptr : &tasks[i]);
      return;
    }
    auto &push = p.summary_push[i];
    const auto source_task = p.summary_task_indices[i];
    const auto heads = static_cast<std::size_t>(push.query_head_count);
    const auto rows = static_cast<std::size_t>(p.summary_row_counts[i]);
    const auto summary_stride = checked_add(
        2, static_cast<std::size_t>(push.value_dim), "summary stride");
    const auto summary_span = checked_add(
        checked_mul(rows - 1, push.summary_row_stride, "summary row span"),
        checked_mul(checked_add(checked_mul(heads - 1, push.tasks_per_head,
                                            "summary head span"),
                                1, "summary span"),
                    summary_stride, "summary span"),
        "summary span");
    const auto key_range_elements =
        checked_add(checked_mul(static_cast<std::size_t>(std::max(1u, push.token_count) - 1),
                                push.key_row_stride, "key descriptor stride"),
                    push.key_dim, "key descriptor elements");
    const auto value_range_elements = checked_add(
        checked_mul(static_cast<std::size_t>(std::max(1u, push.token_count) - 1),
                    push.value_row_stride, "value descriptor stride"),
        p.compiled_rotary_dim.value_or(push.value_dim),
        "value descriptor elements");
    if (p.sealed_summary) {
      const auto *page = p.summary_token_tiles || p.task_kv_tiles.empty() ||
                                 !p.task_kv_tiles[source_task]
          ? nullptr : &*p.task_kv_tiles[source_task];
      const auto key_span_f32 = checked_add(
          key_range_elements,
          checked_mul(push.kv_head_count - 1, push.key_dim,
                      "sealed key heads"),
          "sealed key span");
      const auto value_span_f32 = checked_add(
          value_range_elements,
          checked_mul(push.kv_head_count - 1,
                      p.compiled_rotary_dim.value_or(push.value_dim),
                      "sealed value heads"),
          "sealed value span");
      const auto encoded_end = [&](std::size_t offset, std::size_t dim,
                                   const char *name) {
        const auto row_width = checked_mul(push.kv_head_count, dim, name);
        if (offset % row_width)
          throw std::invalid_argument("sealed encoded row offset is invalid");
        const auto rows = checked_add(offset / row_width, push.token_count,
                                      name);
        const auto blocks = checked_add(dim, 31, name) / 32;
        return checked_mul(
            checked_mul(checked_mul(rows, push.kv_head_count, name), blocks,
                        name),
            kv_block_payload_bytes(*p.block_format), name);
      };
      const bool key_exceeds = page && (
          p.block_format
              ? encoded_end(push.key_offset, push.key_dim,
                            "sealed encoded key") > page->key_size_bytes
              : push.key_offset < page->key_offset_bytes / sizeof(float) ||
                    float32_bytes(checked_add(push.key_offset -
                                          page->key_offset_bytes / sizeof(float),
                                      key_span_f32, "sealed key end"),
                          "sealed key end") > page->key_size_bytes);
      const bool value_exceeds = page && (
          p.block_format && !p.compiled_rotary_dim
              ? encoded_end(push.value_offset, push.value_dim,
                            "sealed encoded value") > page->value_size_bytes
              : push.value_offset < page->value_offset_bytes / sizeof(float) ||
                    float32_bytes(checked_add(push.value_offset -
                                          page->value_offset_bytes / sizeof(float),
                                      value_span_f32, "sealed value end"),
                          "sealed value end") > page->value_size_bytes);
      if (key_exceeds || value_exceeds)
        throw std::invalid_argument("sealed summary exceeds page payload");
      const auto rotary = p.rotary_query_device ? p.rotary_query_device
                                                 : p.query_device;
      SealedSummaryPushConstants fixed_push{push, 0, 0,
          {{{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}}}};
      if (p.summary_token_tiles) {
        fixed_push.addresses[0] = *reduction_frame;
        fixed_push.addresses[2][0] = 1; // Dense token tiles, with both plane roots unchanged.
        const auto tile =
            summary_invocation_tile(p, *config, tasks[source_task], source_task);
        fixed_push.addresses[3] = {tile[0], tile[2]};
        fixed_push.kv_format =
            p.block_format ? static_cast<std::uint32_t>(*p.block_format) : 0u;
        fixed_push.base.query_offset = u32(
            push.query_offset - p.query_base_offset, "summary query row");
        fixed_push.base.rotary_query_offset = p.rotary_query_device
            ? u32(push.rotary_query_offset - p.rotary_query_base_offset,
                  "summary rotary row") : 0;
        fixed_push.base.key_offset = fixed_push.base.value_offset = 0;
        fixed_push.base.token_count = u32(config->tile_tokens, "summary tile capacity");
      } else if (current_roots) {
        // Current-frame commands contain page-relative coordinates only.
        // Exact payload checks above remain admission checks, but resolving
        // and discarding five physical descriptors per tile is unnecessary.
        const auto tile = summary_invocation_tile(p, *config, tasks[source_task], source_task);
        const auto unit = p.gpu_reservation->config().token_layout(p.layer).prefix(
            p.gpu_reservation->config().tokens_per_page);
        const auto plane_offset = [&](bool key) {
          const auto &root = key ? p.resident_kv_planes->keys : p.resident_kv_planes->values;
          const auto stride = key ? unit.keys : unit.values;
          const auto relative = checked_mul(tile[1], stride, "summary interval offset");
          if (page) {
            const auto start = key ? page->key_offset_bytes : page->value_offset_bytes;
            const auto expected = checked_add(root.offset_bytes, relative, "summary plane address");
            if (start != expected)
              throw std::logic_error("summary tile is outside its retained KV interval");
          }
          return u32(relative / sizeof(float), "summary interval offset");
        };
        fixed_push.base = push;
        fixed_push.kv_format = p.block_format ? static_cast<std::uint32_t>(*p.block_format) : 0u;
        fixed_push.addresses[0] = *reduction_frame;
        fixed_push.addresses[1] = {tile[1], plane_offset(true)};
        fixed_push.addresses[2] = {0, plane_offset(false)};
        fixed_push.addresses[3] = {tile[0], tile[2]};
        fixed_push.base.query_offset = u32(
            push.query_offset - p.query_base_offset, "summary query row");
        fixed_push.base.rotary_query_offset = p.rotary_query_device
            ? u32(push.rotary_query_offset - p.rotary_query_base_offset,
                  "summary rotary row") : 0;
        if (p.explicit_noncausal_tiles) {
          // Port roots still come from the current invocation. This tile
          // binds its exact offset and count within the selected page.
          if (!p.block_format) {
            fixed_push.base.key_offset -=
                u32(page->key_offset_bytes / sizeof(float), "image key page");
            fixed_push.base.value_offset -=
                u32(page->value_offset_bytes / sizeof(float), "image value page");
          }
        } else {
          fixed_push.base.key_offset = fixed_push.base.value_offset = 0;
          fixed_push.base.token_count =
              u32(config->tile_tokens, "summary tile capacity");
          fixed_push.address_alignment_padding = u32(
              p.gpu_reservation->config().tokens_per_page, "summary page tokens");
        }
      } else {
        fixed_push = SealedSummaryPushConstants{
            push,
            p.block_format ? static_cast<std::uint32_t>(*p.block_format) : 0u,
            0u,
            {attention_operand_address(
                 {p.runtime->place(), p.query_device->vulkan_buffer(),
                  checked_mul(push.query_offset, p.activation.input_element_bytes,
                              "sealed query offset"),
                  checked_mul(checked_mul(checked_mul(rows, heads,
                                                     "sealed query rows"),
                                         push.key_dim, "sealed query heads"),
                              p.activation.input_element_bytes,
                              "sealed query span")},
                 p.activation.input_element_bytes),
             attention_operand_address(
                 {p.runtime->place(), (p.task_key_devices.empty() ? p.key_device
                                              : p.task_key_devices[source_task])->vulkan_buffer(),
                  p.block_format ? page->key_offset_bytes
                                 : float32_bytes(push.key_offset, "sealed key offset"),
                  p.block_format ? page->key_size_bytes
                                 : float32_bytes(key_span_f32, "sealed key span")},
                 sizeof(float)),
             attention_operand_address(
                 {p.runtime->place(), (p.task_value_devices.empty() ? p.value_device
                                                : p.task_value_devices[source_task])->vulkan_buffer(),
                  p.block_format && !p.compiled_rotary_dim
                      ? page->value_offset_bytes
                      : float32_bytes(push.value_offset, "sealed value offset"),
                  p.block_format && !p.compiled_rotary_dim
                      ? page->value_size_bytes
                      : float32_bytes(value_span_f32, "sealed value span")},
                 sizeof(float)),
             attention_operand_address(
                 {p.runtime->place(), p.summary_device->vulkan_buffer(),
                  checked_add(p.summary_device->vulkan_base_offset_bytes(),
                              float32_bytes(push.summary_offset, "sealed summary offset"),
                              "sealed summary offset"),
                  float32_bytes(summary_span, "sealed summary span")},
                 sizeof(float)),
             attention_operand_address(
                 {p.runtime->place(), rotary->vulkan_buffer(),
                  checked_mul(push.rotary_query_offset,
                              p.activation.input_element_bytes,
                              "sealed rotary offset"),
                  checked_mul(
                      p.compiled_rotary_dim
                          ? checked_mul(checked_mul(rows, heads,
                                                    "sealed rotary rows"),
                                        *p.compiled_rotary_dim,
                                        "sealed rotary heads")
                          : 1,
                      p.activation.input_element_bytes,
                      "sealed rotary span")},
                 p.activation.input_element_bytes)}};
        fixed_push.base.query_offset = fixed_push.base.summary_offset =
            fixed_push.base.rotary_query_offset = 0;
        if (!p.block_format)
          fixed_push.base.key_offset = 0;
        if (!p.block_format || p.compiled_rotary_dim)
          fixed_push.base.value_offset = 0;
      }
      if (reduction_frame) {
        fixed_push.base.score_scale = 0.0f;
        fixed_push.base.score_transform_parameter = 0.0f;
      }
      p.sealed_summary_push.push_back(fixed_push);
      push_summary_constants(p, command, i);
      p.dispatches[i].encode(command);
      return;
    }

    admitted_fault();
  };
  const auto record_reduction = [&](std::size_t i) {
    auto &push = p.reduce_push[i];
    const auto heads = static_cast<std::size_t>(push.query_head_count);
    const VulkanDeviceBuffer &sink = p.sink_device
                                         ? p.sink_device->vulkan_buffer()
                                         : p.summary_device->vulkan_buffer();
    if (!p.sink_device)
      push.sink_offset = 0;
    {
      const auto summary_begin = checked_add(
          p.summary_device->vulkan_base_offset_bytes(),
          float32_bytes(checked_mul(push.task_begin, push.summary_stride,
                            "fixed reduction summary offset"),
                "fixed reduction summary offset"),
          "fixed reduction summary offset");
      const std::array addresses{
          attention_operand_address(
              {p.runtime->place(), p.summary_device->vulkan_buffer(),
               summary_begin,
               float32_bytes(checked_mul(heads,
                                 checked_mul(push.task_count,
                                             push.summary_stride,
                                             "fixed reduction summary span"),
                                 "fixed reduction summary span"),
                     "fixed reduction summary span")},
              sizeof(float)),
          attention_operand_address(
              {p.runtime->place(), p.output_device->vulkan_buffer(),
               float32_bytes(push.output_offset, "fixed reduction output offset"),
               float32_bytes(checked_mul(heads, push.value_dim,
                                 "fixed reduction output span"),
                     "fixed reduction output span")},
              sizeof(float)),
          attention_operand_address(
              {p.runtime->place(), sink,
               p.sink_device
                   ? float32_bytes(push.sink_offset, "fixed reduction sink offset")
                   : p.summary_device->vulkan_base_offset_bytes(),
               float32_bytes(p.sink_device ? heads : 1,
                     "fixed reduction sink span")},
              sizeof(float))};
      auto fixed_push = FixedReducePushConstants{push, addresses};
      fixed_push.base.task_begin = fixed_push.base.output_offset =
          fixed_push.base.sink_offset = 0;
      if (reduction_frame) {
        fixed_push.addresses = {*reduction_frame, {0, 0}, {0, 0}};
        fixed_push.base.task_begin = u32(
            checked_mul(push.task_begin, push.summary_stride,
                        "reduction summary row"), "reduction summary row");
        fixed_push.base.sink_offset = p.sink_device
            ? u32(push.sink_offset - p.sink_base_offset, "reduction sink head")
            : 0;
        fixed_push.base.output_offset = u32(
            push.output_offset - p.output_base_offset, "reduction output row");
      }
      p.fixed_reduce_push.push_back(fixed_push);
      command.pushConstants(p.reduce_pipeline->pipeline_layout(),
                            vk::ShaderStageFlagBits::eCompute, 0,
                            sizeof(fixed_push), &fixed_push);
      p.dispatches[summary_count + i].encode(command);
      return;
    }
  };
  record_attention_summary_passes(p, command, record_summary, record_reduction);
  // A later transfer or device consumer may use the context in another
  // submission after this fence; publish its shader writes explicitly.
  vk::MemoryBarrier output_barrier(vk::AccessFlagBits::eShaderWrite,
                                   vk::AccessFlagBits::eTransferRead |
                                       vk::AccessFlagBits::eShaderRead);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                          vk::PipelineStageFlagBits::eTransfer |
                              vk::PipelineStageFlagBits::eComputeShader,
                          {}, 1, &output_barrier, 0, nullptr, 0, nullptr);
  command.end();
}

// Replays the prepared BDA push values into a caller-owned primary.
// Preparation owns the pipelines; replay changes only command-buffer granularity.
void replay_attention_commands(PreparedSingleGpuPagedAttention::Impl &p,
                               vk::CommandBuffer command) {
  if (!p.selected_reader)
    check_attention_summary_workspace(p);
  const auto summary_count = p.compact_summary_push.empty()
                                 ? p.summary_push.size()
                                 : p.compact_summary_push.size();
  if (!command || (!p.retained_compute.empty() &&
                   p.retained_compute.size() != p.dispatches.size()))
    admitted_fault();
  auto source_access = vk::AccessFlagBits::eTransferWrite |
                       vk::AccessFlagBits::eShaderWrite;
  vk::AccessFlags destination_access = vk::AccessFlagBits::eShaderRead;
  if (p.uses_execution_summary_workspace || p.selected_reader) {
    // A summary/reduction pair uses the same scratch as preceding pairs on
    // this compute queue. Its first writer must follow every prior use.
    source_access |= vk::AccessFlagBits::eShaderRead;
    destination_access |= vk::AccessFlagBits::eShaderWrite;
  }
  const vk::MemoryBarrier input_barrier(source_access, destination_access);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                              vk::PipelineStageFlagBits::eComputeShader,
                          vk::PipelineStageFlagBits::eComputeShader, {}, 1,
                          &input_barrier, 0, nullptr, 0, nullptr);
  if (!p.selected_reader)
    publish_attention_frame(p, command);
  if (p.selected_reader) {
    auto &selected = *p.selected_reader;
    PreparedSingleGpuTransformerGemm::record_retained_cohort_calls(
        selected.stage_views, 1, p.runtime, command, selected.handles);
  } else if (p.decode_block) {
    if (!p.retained_compute.empty())
      p.dispatches.front().execute_retained_secondary(
          command, p.retained_compute.front());
    else
      encode_decode_block(p, command);
  } else {
    const auto record_summary = [&](std::size_t index) {
      if (!p.retained_compute.empty())
        p.dispatches[index].execute_retained_secondary(
            command, p.retained_compute[index]);
      else {
        push_summary_constants(p, command, index);
        p.dispatches[index].replay(command);
      }
    };
    const auto record_reduction = [&](std::size_t index) {
      const auto dispatch = summary_count + index;
      if (!p.retained_compute.empty())
        p.dispatches[dispatch].execute_retained_secondary(
            command, p.retained_compute[dispatch]);
      else {
        command.pushConstants(p.reduce_pipeline->pipeline_layout(),
                              vk::ShaderStageFlagBits::eCompute, 0,
                              sizeof(FixedReducePushConstants),
                              &p.fixed_reduce_push.at(index));
        p.dispatches[dispatch].replay(command);
      }
    };
    record_attention_summary_passes(p, command, record_summary, record_reduction);
  }
  const vk::MemoryBarrier output_barrier(vk::AccessFlagBits::eShaderWrite,
                                         vk::AccessFlagBits::eTransferRead |
                                             vk::AccessFlagBits::eShaderRead);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                          vk::PipelineStageFlagBits::eTransfer |
                              vk::PipelineStageFlagBits::eComputeShader,
                          {}, 1, &output_barrier, 0, nullptr, 0, nullptr);
}

void prepare_selected_attention_secondaries(PreparedSingleGpuPagedAttention::Impl &reader) {
  auto &selected = *reader.selected_reader;
  if (selected.handles.empty())
    selected.handles = PreparedSingleGpuTransformerGemm::append_retained_cohort_secondaries(
        selected.stage_views, 1, reader.runtime, selected.secondaries);
}

void replay_decode_cohort_compute(
    PreparedSingleGpuPagedAttention::Impl::DecodeCohort &cohort,
    vk::CommandBuffer command) {
  const auto pipeline = cohort.pipeline;
  if (!pipeline || !cohort.fixed_push)
    admitted_fault();
  command.bindPipeline(vk::PipelineBindPoint::eCompute,
                       pipeline->pipeline());
  command.pushConstants(pipeline->pipeline_layout(),
                        vk::ShaderStageFlagBits::eCompute, 0,
                        sizeof(*cohort.fixed_push), &*cohort.fixed_push);
  if (cohort.dispatch.has_encoding())
    cohort.dispatch.replay(command);
  else
    cohort.dispatch.encode(command);
}

// Selects a single decode dispatch for causal visibility inside the
// prepared K and V planes.
bool try_prepare_decode_block_resources(
    PreparedSingleGpuPagedAttention::Impl &p,
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const PagedCachedAttentionTask> tasks,
    const SingleGpuPagedAttentionLimits &limits, std::size_t query_bytes,
    std::size_t output_bytes, std::size_t sink_bytes,
    bool evaluation_owned_fence, bool defer_decode_cohort_dispatch,
    bool compiled_range_binding = false) {
  if (!p.gpu_reservation ||
      (p.block_format && !defer_decode_cohort_dispatch) ||
      (!p.fused_summary && !defer_decode_cohort_dispatch) ||
      (!defer_decode_cohort_dispatch &&
       (p.query_rows != 1 || p.compiled_rotary_dim ||
        p.activation.input_element_bytes != sizeof(float))) ||
      tasks.empty() ||
      (compiled_range_binding ? !p.compiled_kv_planes : !p.resident_kv_planes))
    return false;
  const auto heads = static_cast<std::size_t>(config.query_head_count);
  const auto kv_heads = static_cast<std::size_t>(config.kv_head_count);
  const auto key_dim = static_cast<std::size_t>(config.key_head_dim);
  const auto value_dim = static_cast<std::size_t>(config.value_head_dim);
  const auto tokens_per_page =
      static_cast<std::size_t>(p.gpu_reservation->config().tokens_per_page);
  // The shader's fixed shared tile is an execution limit, not a production
  // admission limit: larger page geometries retain the canonical path.
  if (tokens_per_page > 16)
    return false;
  const auto key_row = p.block_format
      ? kv_page_byte_layout(1, static_cast<int>(kv_heads),
                            static_cast<int>(key_dim), 0, p.block_format, 1)
                .payload_bytes / sizeof(std::uint32_t)
      : checked_mul(kv_heads, key_dim, "decode key row");
  const auto physical_value_dim = p.compiled_rotary_dim.value_or(value_dim);
  const auto value_row =
      p.block_format && !p.compiled_rotary_dim
          ? kv_page_byte_layout(1, static_cast<int>(kv_heads),
                                static_cast<int>(physical_value_dim), 0,
                                p.block_format, 1)
                    .payload_bytes /
                sizeof(std::uint32_t)
          : checked_mul(kv_heads, physical_value_dim, "decode value row");
  const auto logical_begin = tasks.front().logical_begin;
  const auto logical_end = p.gpu_authorization->candidate_end();
  if (logical_begin < 0 || logical_end <= logical_begin)
    return false;
  const auto &planes = compiled_range_binding ? *p.compiled_kv_planes : *p.resident_kv_planes;
  const auto unit_layout = p.gpu_reservation->config().token_layout(p.layer).prefix(tokens_per_page);
  // A cold one-block recording uses the same causal geometry as its retained
  // owner. Validate the explicit list before replacing the summary dispatches.
  std::size_t index = compiled_range_binding ? tasks.size() : 0;
  if (!compiled_range_binding) {
    for (std::size_t row = 0; row < p.query_rows; ++row) {
      const int end = p.gpu_authorization->candidate_begin() + static_cast<int>(row) + 1;
      const int begin = config.sliding_window ? std::max(0, end - config.sliding_window) : 0;
      for (std::size_t head = 0; head < heads; ++head) {
        int cursor = begin;
        while (cursor < end) {
          if (index == tasks.size())
            return false;
          const auto &task = tasks[index++];
          const auto boundary = checked_add(static_cast<std::size_t>(cursor),
              tokens_per_page - static_cast<std::size_t>(cursor) % tokens_per_page,
              "decode tile boundary");
          if (task.query_row != static_cast<int>(row) ||
              task.query_head != static_cast<int>(head) ||
              task.logical_begin != cursor ||
              static_cast<std::size_t>(task.logical_end) !=
                  std::min(boundary, static_cast<std::size_t>(end)))
            return false;
          cursor = task.logical_end;
        }
      }
    }
  }
  if (index != tasks.size() ||
      (!defer_decode_cohort_dispatch &&
       (limits.command_buffers < 1 || limits.fences < 1)))
    return false;
  const bool timing_enabled =
      p.runtime->timing_mode() == VulkanTimingMode::EnabledIfSupported &&
      p.runtime->capability_snapshot().timestamp_availability ==
          VulkanTimestampAvailability::Supported;
  if (!defer_decode_cohort_dispatch && timing_enabled &&
      limits.timestamp_query_pairs < 1)
    return false;
  // A declined ordinary cohort uses this same individual shader within the
  // evaluation primary. Its possible timing demand is planned here,
  // but no resource is allocated unless that cold alternative is selected.
  if (defer_decode_cohort_dispatch && p.query_rows == 1 &&
      !p.compiled_rotary_dim &&
      p.activation.input_element_bytes == sizeof(float) &&
      timing_enabled && limits.timestamp_query_pairs < 1)
    throw std::length_error("deferred attention replay capacity exhausted");

  const auto key_page_stride = unit_layout.keys / sizeof(float);
  const auto value_page_stride = unit_layout.values / sizeof(float);
  const auto first_page_token =
      static_cast<std::size_t>(logical_begin) % tokens_per_page;
  const auto token_count =
      static_cast<std::size_t>(logical_end - logical_begin);
  const auto last_absolute =
      checked_add(first_page_token, token_count - 1, "decode last token");
  const auto last_page = last_absolute / tokens_per_page;
  const auto last_page_token = last_absolute % tokens_per_page;
  const auto key_span = checked_add(
      checked_add(
          checked_mul(last_page, key_page_stride, "decode key page span"),
          checked_mul(last_page_token, key_row, "decode key row span"),
          "decode key span"),
      key_row, "decode key span");
  const auto value_span = checked_add(
      checked_add(
          checked_mul(last_page, value_page_stride, "decode value page span"),
          checked_mul(last_page_token, value_row, "decode value row span"),
          "decode value span"),
      value_row, "decode value span");
  const auto maximum_range = static_cast<std::size_t>(
      p.runtime->capability_snapshot().single_storage_buffer_limit());
  if (float32_bytes(key_span, "decode key span") > maximum_range ||
      float32_bytes(value_span, "decode value span") > maximum_range)
    return false;

  const auto key_offset = planes.keys.offset_bytes;
  const auto value_offset = planes.values.offset_bytes;
  if (key_offset % sizeof(float) || value_offset % sizeof(float) ||
      unit_layout.keys % sizeof(float) || unit_layout.values % sizeof(float) ||
      float32_bytes(key_span, "compiled key span") > planes.keys.size_bytes ||
      float32_bytes(value_span, "compiled value span") > planes.values.size_bytes)
    return false;
  p.decode_block_push.emplace(DecodeBlockPushConstants{
      u32(key_dim, "decode key dim"),
      u32(value_dim, "decode value dim"),
      u32(token_count, "decode tokens"),
      u32(first_page_token, "decode first page token"),
      u32(tokens_per_page, "decode page tokens"),
      config.score_transform == AttentionScoreTransform::Softcap ? 1u : 0u,
      config.score_scale,
      config.score_transform_param,
      u32(p.query_base_offset, "decode query offset"),
      u32(key_offset / sizeof(float), "decode key offset"),
      u32(value_offset / sizeof(float), "decode value offset"),
      u32(key_row, "decode key row"),
      u32(value_row, "decode value row"),
      u32(key_page_stride, "decode key page stride"),
      u32(value_page_stride, "decode value page stride"),
      u32(p.output_base_offset, "decode output offset"),
      u32(p.sink_base_offset, "decode sink offset"),
      sink_bytes ? 1u : 0u,
      u32(heads, "decode heads"),
      u32(kv_heads, "decode KV heads")});
  p.compiled_sliding_window =
      config.visibility == PagedCachedAttentionVisibility::SlidingCausal
          ? u32(static_cast<std::size_t>(config.sliding_window),
                "compiled decode window")
          : 0;
  p.decode_block = true;
  p.head_batched = true;
  const auto local_size =
      p.computation_mode == ComputationMode::Correctness ? 32u : 128u;
  validate_vulkan_operation_resources(
      p.runtime->capability_snapshot(),
      {kDecodeBlockDescriptorCount,
       std::max({query_bytes, float32_bytes(key_span, "decode keys"),
                 float32_bytes(value_span, "decode values"), output_bytes, sink_bytes}),
       output_bytes, 0, local_size, local_size, 1, 1, 1, 1, 1});
  p.decode_cohort_dispatch_deferred = defer_decode_cohort_dispatch;
  if (defer_decode_cohort_dispatch)
    return true;
  prepare_decode_block_dispatch(p);
  if (!evaluation_owned_fence) {
    prepare_decode_block_resources(p);
    auto device = p.runtime->device();
    p.command_pool = device.createCommandPoolUnique(
        {vk::CommandPoolCreateFlagBits::eTransient,
         p.runtime->compute_queue_family_index()});
    auto command_buffers = device.allocateCommandBuffersUnique(
        {*p.command_pool, vk::CommandBufferLevel::ePrimary, 1});
    p.command_buffer = std::move(command_buffers.front());
    p.fence = device.createFenceUnique({});
    record_attention_commands(p);
  }
  return true;
}

// Builds the canonical summary/reduction pipeline for transient or retained
// page inputs. Performance may replace only the ordinary page-summary module;
// operand pointers, partial summaries, cross-page reduction and lifecycle stay
// under this same owner.
void prepare_attention_dispatch_resources(
    PreparedSingleGpuPagedAttention::Impl &p,
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const PagedCachedAttentionTask> tasks,
    const SingleGpuPagedAttentionLimits &limits, std::size_t query_bytes,
    std::size_t key_bytes, std::size_t value_bytes, std::size_t summary_bytes,
    std::size_t output_bytes, std::size_t sink_bytes,
    std::size_t retained_device, bool evaluation_owned_fence) {
  auto *impl = &p;
  const auto &runtime = p.runtime;
  const auto identity = p.identity;
  const auto rows = p.query_rows;
  const auto heads = static_cast<std::size_t>(config.query_head_count);
  const auto key_dim = static_cast<std::size_t>(config.key_head_dim);
  const auto value_dim = static_cast<std::size_t>(config.value_head_dim);
  const auto kv_heads = static_cast<std::size_t>(config.kv_head_count);
  const auto key_row = checked_mul(kv_heads, key_dim, "key row");
  // Compact tiles step by physical latent words; rotary and all arithmetic
  // dimensions remain FP32 logical coordinates.
  const auto compact_key_row = p.kv_b_device && p.block_format
      ? kv_page_byte_layout(1, config.kv_head_count, config.key_head_dim, 0,
                            p.block_format, sizeof(float)).payload_bytes /
            sizeof(float)
      : key_row;
  const auto value_row = checked_mul(
      kv_heads, p.compiled_rotary_dim.value_or(value_dim), "value row");
  const auto summary_stride = checked_add(2, value_dim, "summary stride");
  const auto summaries = tasks.size();
  const auto reductions = checked_mul(rows, heads, "reduction count");
  const auto logical_begin = p.logical_begin;
  if (!p.summary_token_tiles &&
      ((!p.task_key_devices.empty() && p.task_key_devices.size() != summaries) ||
      (!p.task_value_devices.empty() &&
       p.task_value_devices.size() != summaries) ||
      p.task_key_devices.size() != p.task_value_devices.size() ||
      (!p.task_key_offsets.empty() && p.task_key_offsets.size() != summaries) ||
      (!p.task_value_offsets.empty() &&
       p.task_value_offsets.size() != summaries)))
    throw std::invalid_argument(
        "paged attention physical task binding is incomplete");
  const bool compact_mla = static_cast<bool>(p.kv_b_device);
  const bool fixed = static_cast<bool>(p.fixed_buffers);
  p.sealed_summary = !compact_mla;
  p.sealed_compact_summary =
      compact_mla;

  auto device = runtime->device();
  const vk::PushConstantRange summary_pc(
      vk::ShaderStageFlagBits::eCompute, 0,
      compact_mla ? sizeof(SealedCompactMlaSummaryPushConstants)
                  : sizeof(SealedSummaryPushConstants));
  const vk::PushConstantRange reduce_pc(
      vk::ShaderStageFlagBits::eCompute, 0,
      sizeof(FixedReducePushConstants));
  const std::span<const std::uint32_t> summary_words =
      p.sealed_compact_summary
          ? std::span<const std::uint32_t>(
                kCompactMlaAttentionSealedSummaryFp32Spv)
      : activation_shader(
              p.block_format
                  ? impl->batch_prefill_rows
                        ? impl->fused_summary
                              ? kDtype4PagedAttentionEncodedSealedRowBatchFused
                              : kDtype4PagedAttentionEncodedSealedRowBatchSummary
                        : impl->fused_summary
                              ? kDtype4PagedAttentionEncodedSealedFused
                              : kDtype4PagedAttentionEncodedSealedSummary
                  : impl->batch_prefill_rows
                        ? impl->fused_summary
                              ? kDtype4PagedAttentionSealedRowBatchFused
                              : kDtype4PagedAttentionSealedRowBatchSummary
                        : impl->fused_summary
                              ? kDtype4PagedAttentionSealedFused
                              : kDtype4PagedAttentionSealedSummary,
              impl->activation, false);
  const auto reduce_words =
      std::span<const std::uint32_t>(kPagedAttentionReduceFixedFp32Spv);
  std::vector<std::uint32_t> summary_counts;
  std::vector<std::uint32_t> reduce_counts;

  std::vector<VulkanComputeSpecializationConstant> summary_specialization;
  if (p.sealed_summary || p.sealed_compact_summary) {
    summary_specialization.emplace_back(
        11, p.fixed_buffers && p.invocation_arguments ? 1u : 0u);
    summary_specialization.emplace_back(12, p.invocation_root ? 1u : 0u);
  }

  std::vector<VulkanComputeSpecializationConstant> reduce_specialization;
  {
    reduce_specialization.emplace_back(
        11, p.fixed_buffers && p.invocation_arguments ? 1u : 0u);
    reduce_specialization.emplace_back(12, p.invocation_root ? 1u : 0u);
  }
  // The runtime cache key must distinguish every shader selection even when
  // its binding shape and push size happen to match another selection.
  const std::uint32_t summary_selector =
      (compact_mla ? 1u : 0u) | (fixed ? 2u : 0u) |
      (p.sealed_summary ? 4u : 0u) |
      (p.sealed_compact_summary ? 8u : 0u) |
      (p.block_format ? 16u : 0u) |
      (impl->batch_prefill_rows ? 32u : 0u) |
      (impl->fused_summary ? 64u : 0u) |
      (compact_mla
           ? 0u
           : static_cast<std::uint32_t>(
                 activation_pipeline_variant(impl->activation))
                 << 8);
  impl->summary_pipeline = runtime->acquire_compute_pipeline(
      vulkan_kernel_identity(compact_mla
                                 ? VulkanKernelId::CompactMlaPageSummaryFloat32
                                 : VulkanKernelId::PagedKvPageSummaryFloat32),
      VulkanComputePipelineVariant::PagedAttentionDispatch, summary_words,
      summary_counts, summary_pc.size, summary_selector,
      summary_specialization);
  impl->reduce_pipeline = runtime->acquire_compute_pipeline(
      vulkan_kernel_identity(VulkanKernelId::PagedKvReductionFloat32),
      VulkanComputePipelineVariant::PagedAttentionDispatch, reduce_words,
      reduce_counts, reduce_pc.size, 1u,
      reduce_specialization);
  const auto units = reductions;
  // Ordinary GQA pages share one physical K/V page across heads. Compact MLA
  // instead retains a potentially large per-head KV-B range, so its existing
  // bounded one-head descriptors remain separate.
  impl->head_batched = static_cast<bool>(impl->gpu_reservation) && !compact_mla;
  std::size_t summary_dispatches = summaries;
  std::size_t reduction_dispatches = units;
  if (impl->head_batched) {
    summary_dispatches = 0;
    std::size_t grouping_cursor = 0;
    for (std::size_t row = 0; row < rows; ++row) {
      const auto unit = checked_mul(row, heads, "resident row unit");
      while (
          grouping_cursor < tasks.size() &&
          static_cast<std::size_t>(tasks[grouping_cursor].query_row) * heads +
                  static_cast<std::size_t>(tasks[grouping_cursor].query_head) <
              unit)
        ++grouping_cursor;
      std::size_t row_end = grouping_cursor;
      while (row_end < tasks.size() &&
             static_cast<std::size_t>(tasks[row_end].query_row) * heads +
                     static_cast<std::size_t>(tasks[row_end].query_head) ==
                 unit)
        ++row_end;
      const auto row_tiles = row_end - grouping_cursor;
      if (row_tiles == 0)
        throw std::invalid_argument("resident attention row has no tiles");
      summary_dispatches = checked_add(summary_dispatches, row_tiles,
                                       "resident summary dispatches");
    }
    reduction_dispatches = rows;
  }
  const auto dispatch_count = checked_add(
      summary_dispatches, reduction_dispatches, "attention dispatches");
  const bool timing_enabled =
      runtime->timing_mode() == VulkanTimingMode::EnabledIfSupported &&
      runtime->capability_snapshot().timestamp_availability ==
          VulkanTimestampAvailability::Supported;
  if (timing_enabled && dispatch_count > limits.timestamp_query_pairs)
    throw std::length_error("paged attention timestamp capacity exceeded");
  validate_vulkan_operation_resources(
      runtime->capability_snapshot(),
      {0,
       std::max({query_bytes, key_bytes, value_bytes, summary_bytes,
                 output_bytes, sink_bytes}),
       retained_device, 0, impl->fused_summary ? 128u : 32u,
       impl->fused_summary ? 128u : 32u, 1, 1, 1, 1, 1});
  impl->summary_push.reserve(summary_dispatches);
  impl->compact_summary_push.reserve(compact_mla ? summary_dispatches : 0);
  impl->reduce_push.reserve(reduction_dispatches);
  impl->summary_task_indices.reserve(summary_dispatches);
  impl->summary_row_counts.reserve(summary_dispatches);
  impl->dispatches.reserve(dispatch_count);
  impl->unit_tasks.reserve(units);
  const auto command_generation = runtime->next_command_generation();
  std::size_t task_cursor = 0;
  for (std::size_t unit = 0; unit < units; ++unit) {
    const auto task_begin = task_cursor;
    while (task_cursor < tasks.size() &&
           static_cast<std::size_t>(tasks[task_cursor].query_row) * heads +
                   static_cast<std::size_t>(tasks[task_cursor].query_head) ==
               unit)
      ++task_cursor;
    if (task_begin == task_cursor)
      throw std::invalid_argument("paged attention reduction has no tasks");
    impl->unit_tasks.push_back({task_begin, task_cursor - task_begin});
  }
  if (task_cursor != summaries)
    throw std::invalid_argument("paged attention task order is invalid");
  const auto block_rows = p.gpu_reservation
      ? ResidentAttentionSummaryLayout::query_block_rows : rows;
  const auto block_task_begin = [&](std::size_t row) {
    return p.unit_tasks[row / block_rows * block_rows * heads].first;
  };

  std::vector<std::size_t> summary_indices;
  std::vector<std::size_t> summary_head_counts;
  std::vector<std::size_t> summary_tasks_per_head;
  std::vector<std::size_t> summary_row_counts;
  std::vector<std::size_t> summary_row_strides;
  summary_indices.reserve(summary_dispatches);
  summary_head_counts.reserve(summary_dispatches);
  summary_tasks_per_head.reserve(summary_dispatches);
  summary_row_counts.reserve(summary_dispatches);
  summary_row_strides.reserve(summary_dispatches);
  if (impl->head_batched) {
    // All heads of one row have the same causal tile boundaries and page
    // owner. Preserve their independent serial arithmetic while making the
    // head dimension GPU work rather than host-recorded dispatches.
    std::vector<bool> grouped(summaries, false);
    for (std::size_t row = 0; row < rows; ++row) {
      const auto first_unit = checked_mul(row, heads, "resident row unit");
      const auto [first_begin, tile_count] = impl->unit_tasks[first_unit];
      for (std::size_t head = 1; head < heads; ++head) {
        const auto [head_begin, head_tiles] =
            impl->unit_tasks[first_unit + head];
        if (head_tiles != tile_count)
          throw std::invalid_argument(
              "resident attention head tile counts differ");
        for (std::size_t tile = 0; tile < tile_count; ++tile) {
          const auto &first = tasks[first_begin + tile];
          const auto &other = tasks[head_begin + tile];
          if (other.query_row != first.query_row ||
              other.query_head != static_cast<int>(head) ||
              other.logical_begin != first.logical_begin ||
              other.logical_end != first.logical_end ||
              (!impl->summary_token_tiles &&
               (impl->task_kv_tiles[head_begin + tile] !=
                  impl->task_kv_tiles[first_begin + tile] ||
              impl->task_key_offsets[head_begin + tile] !=
                  impl->task_key_offsets[first_begin + tile] ||
              impl->task_value_offsets[head_begin + tile] !=
                  impl->task_value_offsets[first_begin + tile])))
            throw std::invalid_argument(
                "resident attention heads do not share one tile binding");
        }
      }
      for (std::size_t tile = 0; tile < tile_count; ++tile) {
        const auto first_index = first_begin + tile;
        if (grouped[first_index])
          continue;
        const auto &first = tasks[first_index];
        std::size_t grouped_rows = 1;
        std::size_t row_stride = 0;
        if (impl->batch_prefill_rows) {
          const auto block_end = std::min(rows, (row / block_rows + 1) * block_rows);
          for (std::size_t next_row = row + 1; next_row < block_end; ++next_row) {
            const auto [next_begin, next_tiles] =
                impl->unit_tasks[checked_mul(next_row, heads,
                                             "resident next row unit")];
            if (next_tiles != tile_count)
              break;
            const auto next_index = next_begin + tile;
            const auto &next = tasks[next_index];
            const auto index_stride = next_index - first_index;
            // Current-frame shaders intersect each row with its own causal
            // end. Keeping equal ends here would split otherwise identical
            // page tiles merely because prefill rows have different positions.
            // Fixed-push callers still encode one end for the whole dispatch.
            const bool current_visibility =
                impl->sealed_summary && impl->invocation_arguments;
            if ((!impl->summary_capacity_pages && !impl->summary_token_tiles &&
                 (next.logical_begin != first.logical_begin ||
                (!current_visibility && next.logical_end != first.logical_end) ||
                impl->task_kv_tiles[next_index] !=
                    impl->task_kv_tiles[first_index] ||
                impl->task_key_offsets[next_index] !=
                    impl->task_key_offsets[first_index] ||
                impl->task_value_offsets[next_index] !=
                    impl->task_value_offsets[first_index])) ||
                (grouped_rows > 1 &&
                 index_stride != grouped_rows * row_stride))
              break;
            const auto &capability = runtime->capability_snapshot();
            const auto alignment = static_cast<std::size_t>(
                capability.min_storage_buffer_offset_alignment);
            const auto range = static_cast<std::size_t>(
                capability.single_storage_buffer_limit());
            const auto usable_range = range > alignment ? range - alignment : 0;
            const auto candidate_rows = grouped_rows + 1;
            const auto candidate_stride =
                grouped_rows == 1 ? index_stride : row_stride;
            const auto query_bytes = checked_mul(
                checked_mul(checked_mul(candidate_rows, heads,
                                        "batched query rows"),
                            key_dim, "batched query width"),
                impl->activation.input_element_bytes, "batched query bytes");
            const auto last_summary = checked_add(
                checked_mul(candidate_rows - 1, candidate_stride,
                            "batched summary rows"),
                checked_add(checked_mul(heads - 1, tile_count,
                                        "batched summary heads"),
                            1, "batched summary end"),
                "batched summary end");
            const auto summary_bytes = checked_mul(
                checked_mul(last_summary, summary_stride,
                            "batched summary elements"),
                sizeof(float), "batched summary bytes");
            if (candidate_rows > capability.max_workgroup_count_y ||
                query_bytes > usable_range ||
                summary_bytes > usable_range)
              break;
            if (grouped_rows == 1)
              row_stride = index_stride;
            grouped[next_index] = true;
            ++grouped_rows;
          }
        }
        summary_indices.push_back(first_index);
        summary_head_counts.push_back(heads);
        summary_tasks_per_head.push_back(tile_count);
        summary_row_counts.push_back(grouped_rows);
        summary_row_strides.push_back(
            checked_mul(row_stride, summary_stride, "resident row stride"));
      }
    }
  } else {
    for (std::size_t index = 0; index < summaries; ++index) {
      summary_indices.push_back(index);
      summary_head_counts.push_back(1);
      summary_tasks_per_head.push_back(1);
      summary_row_counts.push_back(1);
      summary_row_strides.push_back(0);
    }
  }
  if (summary_indices.empty() || summary_indices.size() > summary_dispatches)
    throw std::invalid_argument("paged attention summary grouping is invalid");
  auto next_summary = summary_indices.begin();
  for (std::size_t row = 0; row < rows;) {
    row += std::min(block_rows, rows - row);
    const auto end_task = row == rows ? summaries : block_task_begin(row);
    next_summary = std::lower_bound(next_summary, summary_indices.end(), end_task);
    p.summary_passes.push_back({
        static_cast<std::size_t>(next_summary - summary_indices.begin()),
        p.head_batched ? row : row * heads});
  }

  for (std::size_t dispatch_index = 0; dispatch_index < summary_indices.size();
       ++dispatch_index) {
    const auto index = summary_indices[dispatch_index];
    const auto &task = tasks[index];
    const auto summary_slot = index - block_task_begin(task.query_row);
    const auto kv_head =
        static_cast<std::size_t>(task.query_head) / (heads / kv_heads);
    const auto token_offset =
        static_cast<std::size_t>(task.logical_begin - logical_begin);
    const auto query_index =
        checked_add(checked_mul(static_cast<std::size_t>(task.query_row), heads,
                                "query index"),
                    static_cast<std::size_t>(task.query_head), "query index");
    const auto query_offset = checked_add(
        impl->query_base_offset,
        checked_mul(query_index, key_dim, "query offset"), "query offset");
    const auto key_base = impl->summary_token_tiles ? 0 : impl->task_key_offsets.empty()
                              ? checked_mul(token_offset, key_row, "key offset")
                              : impl->task_key_offsets[index];
    const auto value_base =
        impl->summary_token_tiles ? 0 : impl->task_value_offsets.empty()
            ? checked_mul(token_offset, value_row, "value offset")
            : impl->task_value_offsets[index];
    const auto key_offset = checked_add(
        key_base, checked_mul(kv_head, key_dim, "key offset"), "key offset");
    const auto value_offset =
        checked_add(value_base, checked_mul(kv_head, value_dim, "value offset"),
                    "value offset");
    if (compact_mla) {
      const auto query_width =
          checked_add(impl->compact_nope_dim, impl->compact_rope_dim,
                      "compact query head width");
      const auto compact_query_offset = checked_add(
          impl->query_base_offset,
          checked_mul(query_index, query_width, "compact query offset"),
          "compact query offset");
      const auto rotary_query_offset =
          checked_add(impl->rotary_query_base_offset,
                      checked_mul(query_index, impl->compact_rope_dim,
                                  "compact rotary query offset"),
                      "compact rotary query offset");
      impl->compact_summary_push.push_back(
          {u32(key_dim, "latent dim"),
           u32(impl->compact_rope_dim, "rotary dim"),
           u32(impl->compact_nope_dim, "nonrotary dim"),
           u32(value_dim, "value dim"),
           u32(static_cast<std::size_t>(task.logical_end - task.logical_begin),
               "tile tokens"),
           u32(static_cast<std::size_t>(task.query_head), "query head"),
           config.score_scale,
           u32(compact_query_offset, "compact query offset"),
           u32(rotary_query_offset, "compact rotary query offset"),
           u32(key_base, "latent offset"), u32(value_base, "rotary offset"),
           u32(impl->kv_b_base_offset, "KV-B offset"),
           u32(compact_key_row, "latent row stride"),
           u32(impl->compact_rope_dim, "rotary row stride"),
           u32(checked_mul(summary_slot, summary_stride, "summary offset"),
               "summary offset"),
           impl->block_format ? static_cast<std::uint32_t>(*impl->block_format)
                              : 0u});
    } else {
      impl->summary_push.push_back(
          {u32(key_dim, "key dim"), u32(value_dim, "value dim"),
           u32(static_cast<std::size_t>(task.logical_end - task.logical_begin),
               "tile tokens"),
           config.score_transform == AttentionScoreTransform::Softcap ? 1u : 0u,
           config.score_scale, config.score_transform_param,
           u32(query_offset, "query offset"), u32(key_offset, "key offset"),
           u32(value_offset, "value offset"), u32(key_row, "key row stride"),
           u32(value_row, "value row stride"),
           u32(checked_mul(summary_slot, summary_stride, "summary offset"),
               "summary offset"),
           u32(summary_head_counts[dispatch_index], "query head count"),
           u32(impl->head_batched ? kv_heads : 1, "KV head count"),
           u32(summary_tasks_per_head[dispatch_index], "tasks per head"),
           u32(impl->compiled_rotary_dim.value_or(0), "rotary key dimension"),
           u32(checked_add(impl->rotary_query_base_offset,
                           checked_mul(query_index,
                                       impl->compiled_rotary_dim.value_or(0),
                                       "rotary query offset"),
                           "rotary query offset"),
               "rotary query offset"),
           u32(summary_row_strides[dispatch_index], "summary row stride")});
    }
    impl->summary_task_indices.push_back(index);
    impl->summary_row_counts.push_back(
        u32(summary_row_counts[dispatch_index], "summary row count"));
    VulkanDispatchCorrelation correlation;
    correlation.command_generation = command_generation;
    correlation.request_identity = impl->request.value;
    correlation.operation_identity = identity.operation;
    correlation.request_epoch = identity.request_epoch;
    correlation.physical_claim_identity = impl->transaction;
    correlation.packed_rows = rows;
    correlation.logical_range_begin =
        static_cast<std::size_t>(task.logical_begin);
    correlation.logical_range_end = static_cast<std::size_t>(task.logical_end);
    PreparedVulkanDispatch dispatch;
    if (prepare_vulkan_dispatch(
            runtime,
            vulkan_kernel_identity(
                compact_mla ? VulkanKernelId::CompactMlaPageSummaryFloat32
                : impl->block_format && fixed && impl->fused_summary
                    ? VulkanKernelId::PagedKvEncodedFixedFusedPageSummaryFloat32
                : impl->block_format && fixed
                    ? VulkanKernelId::PagedKvEncodedFixedPageSummaryFloat32
                : impl->block_format && impl->fused_summary
                    ? VulkanKernelId::PagedKvEncodedFusedPageSummaryFloat32
                : impl->block_format
                    ? VulkanKernelId::PagedKvEncodedPageSummaryFloat32
                : impl->fused_summary
                    ? VulkanKernelId::PagedKvFusedPageSummaryFloat32
                    : VulkanKernelId::PagedKvPageSummaryFloat32),
            {u32(summary_head_counts[dispatch_index], "summary workgroups"),
             u32(summary_row_counts[dispatch_index], "summary rows"), 1},
            correlation, dispatch) != VulkanDispatchPrepareStatus::Prepared)
      throw std::length_error("paged attention query capacity exhausted");
    dispatch.set_transformer_stage(VulkanTransformerStage::FusedAttention);
    impl->dispatches.push_back(std::move(dispatch));
  }
  const auto reduction_count = impl->head_batched ? rows : units;
  for (std::size_t reduction = 0; reduction < reduction_count; ++reduction) {
    const auto unit = impl->head_batched
                          ? checked_mul(reduction, heads, "reduction row unit")
                          : reduction;
    const auto reduction_heads = impl->head_batched ? heads : 1;
    const auto [begin, count] = impl->unit_tasks[unit];
    impl->reduce_push.push_back(
        {u32(begin - block_task_begin(unit / heads), "summary block begin"),
         u32(count, "task count"),
         u32(value_dim, "value dim"), u32(summary_stride, "summary stride"),
         u32(checked_add(impl->output_base_offset,
                         checked_mul(unit, value_dim, "output offset"),
                         "output offset"),
             "output offset"),
         u32(checked_add(impl->sink_base_offset, unit % heads, "sink offset"),
             "sink"),
         sink_bytes ? 1u : 0u, u32(reduction_heads, "reduction head count")});
    VulkanDispatchCorrelation correlation;
    correlation.command_generation = command_generation;
    correlation.request_identity = impl->request.value;
    correlation.operation_identity = identity.operation;
    correlation.request_epoch = identity.request_epoch;
    correlation.physical_claim_identity = impl->transaction;
    correlation.packed_rows = rows;
    correlation.logical_range_begin = unit;
    correlation.logical_range_end = unit + reduction_heads;
    PreparedVulkanDispatch dispatch;
    if (prepare_vulkan_dispatch(
            runtime,
            vulkan_kernel_identity(VulkanKernelId::PagedKvReductionFloat32),
            {u32(reduction_heads, "reduction workgroups"), 1, 1}, correlation,
            dispatch) != VulkanDispatchPrepareStatus::Prepared)
      throw std::length_error("paged attention query capacity exhausted");
    dispatch.set_transformer_stage(VulkanTransformerStage::FusedAttention);
    impl->dispatches.push_back(std::move(dispatch));
  }
  if (!impl->committed_command) {
    impl->command_pool = device.createCommandPoolUnique(
        {vk::CommandPoolCreateFlagBits::eTransient,
         runtime->compute_queue_family_index()});
    auto command_buffers = device.allocateCommandBuffersUnique(
        {*impl->command_pool, vk::CommandBufferLevel::ePrimary, 1});
    impl->command_buffer = std::move(command_buffers.front());
    if (!evaluation_owned_fence)
      impl->fence = device.createFenceUnique({});
  }
  record_attention_commands(*impl, &config, tasks);
}

} // namespace

PreparedSingleGpuPagedAttention::PreparedSingleGpuPagedAttention() noexcept =
    default;
PreparedSingleGpuPagedAttention::PreparedSingleGpuPagedAttention(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedSingleGpuPagedAttention::PreparedSingleGpuPagedAttention(
    PreparedSingleGpuPagedAttention &&) noexcept = default;
PreparedSingleGpuPagedAttention &PreparedSingleGpuPagedAttention::operator=(
    PreparedSingleGpuPagedAttention &&) noexcept = default;
PreparedSingleGpuPagedAttention::~PreparedSingleGpuPagedAttention() {
  if (impl_ && (impl_->state == Impl::State::Submitted))
    admitted_fault();
}
PreparedSingleGpuPagedAttention::operator bool() const noexcept {
  return impl_ && impl_->state == Impl::State::Prepared;
}

std::shared_ptr<TensorStorage>
PreparedSingleGpuPagedAttention::resident_workspace() const noexcept {
  return impl_ ? impl_->summary_device : nullptr;
}

bool PreparedSingleGpuPagedAttention::try_form_decode_cohort(
    std::span<PreparedSingleGpuPagedAttention *> members,
    std::span<PreparedVulkanKvCandidateWrite *> candidates,
    SingleGpuCompiledDecodeAttention *compiled, const TensorHandle *parameters,
    bool *compiled_built, bool *compiled_reused, bool *compiled_candidate_write,
    std::size_t parameter_row,
    const VulkanBufferSlice *fallback_arguments,
    const VulkanBufferSlice *parameter_root) noexcept {
  if (compiled_built)
    *compiled_built = false;
  if (compiled_reused)
    *compiled_reused = false;
  if (compiled_candidate_write)
    *compiled_candidate_write = false;
  if (members.empty() || members.size() > 32 ||
      candidates.size() != members.size())
    return false;
  VulkanRuntime *diagnostic_runtime = nullptr;
  try {
    auto *first = members.front() ? members.front()->impl_.get() : nullptr;
    if (first && first->runtime)
      diagnostic_runtime = first->runtime.get();
    // A named first failure is essential here: a generic formation failure
    // cannot distinguish a stale prepared-attention state from a capability or
    // storage-layout mismatch in an otherwise eligible Performance cohort.
    const auto reject_compiled = [&](const char *reason) {
      if (compiled)
        report_compiled_decode_unavailable(diagnostic_runtime, reason);
      return false;
    };
    if (!first)
      return reject_compiled("first attention member is absent");
    if (!first->decode_block)
      return reject_compiled("first attention member is not a decode block");
    if (first->decode_cohort)
      return reject_compiled("first attention member already owns a cohort");
    if (!first->evaluation_owned_command)
      return reject_compiled("first attention command is not evaluation-owned");
    if (!first->decode_block_push)
      return reject_compiled("first attention push constants are absent");
    if (first->dispatches.size() !=
        (first->decode_cohort_dispatch_deferred ? 0 : 1))
      return reject_compiled("first attention dispatch state is incompatible");
    if (!first->runtime)
      return reject_compiled("first attention runtime is absent");
    if (!first->runtime->capability_snapshot()
             .storage_buffer_array_dynamic_indexing)
      return reject_compiled("storage-buffer dynamic indexing is unavailable");
    // Only the compiled parameter route represents independent visible
    // intervals. Ordinary cohorts still require identical dynamic push values.
    const bool parameterized_intervals =
        compiled && parameters && parameters->is_valid() &&
        parameters->desc().dtype == TensorDType::UInt32 &&
        parameters->desc().element_count >= members.size() * 4 &&
        parameters->storage()->is_vulkan_storage() &&
        parameters->storage()->is_host_visible() &&
        parameters->storage()->vulkan_buffer().persistently_mapped() &&
        parameters->storage()->vulkan_buffer().persistent_mapped_data() &&
        parameters->storage()->vulkan_buffer().runtime() == first->runtime;
    const bool fixed_fallback_offsets =
        fallback_arguments != nullptr;
    // Every compiled invocation uses the workspace's complete per-member
    // layer record; short legacy views cannot carry its BDA operands.
    const bool shaped_rows =
        parameterized_intervals && parameters->desc().shape.size() == 2 &&
        parameters->desc().shape[0] >= 0 &&
        parameter_row <=
            static_cast<std::size_t>(parameters->desc().shape[0]) &&
        members.size() <=
            static_cast<std::size_t>(parameters->desc().shape[0]) -
                parameter_row;
    const auto minimum_row_words =
        SingleGpuCompiledDecodeAttention::parameter_row_words(
            static_cast<std::size_t>(first->layer) + 1);
    const bool member_strides =
        shaped_rows && minimum_row_words && parameters->desc().shape[1] >= 0 &&
        static_cast<std::size_t>(parameters->desc().shape[1]) >=
            minimum_row_words.value();
    if (parameterized_intervals && !member_strides)
      return reject_compiled(
          "compiled attention requires the complete shaped parameter bank");
    const auto parameter_rows =
        member_strides ? static_cast<std::size_t>(parameters->desc().shape[0])
                       : 0;
    const auto prefix =
        SingleGpuCompiledDecodeAttention::parameter_metadata_prefix_words(
            parameter_rows, static_cast<std::size_t>(first->layer));
    if (!prefix)
      return reject_compiled("compiled attention metadata extent overflows");
    const auto stride_word = member_strides ? prefix.value() : 0;
    constexpr auto record_words =
        SingleGpuCompiledDecodeAttention::parameter_layer_record_words;
    const auto record_row_word = checked_mul(
        parameter_row, record_words, "compiled attention row overflows");
    const auto status_word =
        member_strides ? stride_word + record_row_word + 2 : 0;
    bool dynamic_intervals_differ = false;
    const auto base = *first->decode_block_push;
    const bool encoded = first->block_format.has_value();
    std::size_t rows = 0;
    std::array<std::size_t, 33> row_offsets{};
    for (std::size_t index = 0; index < members.size(); ++index) {
      const auto *member =
          members[index] ? members[index]->impl_.get() : nullptr;
      if (!member || !member->query_rows)
        return reject_compiled("attention cohort member has no query rows");
      rows = std::max(rows, member->query_rows);
      row_offsets[index + 1] =
          checked_add(row_offsets[index], member->query_rows,
                      "attention cohort token-row total overflows");
    }
    const auto total_rows = row_offsets[members.size()];
    const auto input_bytes = first->activation.input_element_bytes;
    const auto input_dtype = activation_tensor_dtype(
        vulkan_activation_storage_mode(first->activation.input));
    const auto source_bytes = [&](std::size_t elements, const char *name) {
      return checked_mul(elements, input_bytes, name);
    };
    if (rows != 1 && !parameterized_intervals)
      return reject_compiled(
          "multi-row attention requires compiled parameters");
    const auto row_extent = [&](std::size_t heads, std::size_t dimension) {
      return checked_mul(rows, checked_mul(heads, dimension, "attention row"),
                         "attention member stride");
    };
    const auto member_offset = [&](std::size_t member, std::size_t stride) {
      return checked_mul(row_offsets[member], stride / rows,
                         "attention compact member offset");
    };
    const auto query_member_stride =
        row_extent(base.query_head_count, base.key_dim);
    const auto output_member_stride =
        row_extent(base.query_head_count, base.value_dim);
    const auto candidate_key_member_stride =
        row_extent(base.kv_head_count, base.key_dim);
    const auto candidate_value_member_stride =
        encoded
            ? row_extent(base.kv_head_count,
                         first->compiled_rotary_dim.value_or(base.value_dim))
            : checked_mul(rows, static_cast<std::size_t>(base.value_row_stride),
                          "attention candidate value stride");
    const auto rotary_member_stride = row_extent(
        base.query_head_count, first->compiled_rotary_dim.value_or(0));
    const auto query_storage =
        first->query_device->vulkan_buffer().storage_identity();
    const auto rotary_storage =
        first->compiled_rotary_dim
            ? first->rotary_query_device->vulkan_buffer().storage_identity()
            : query_storage;
    const auto output_storage =
        first->output_device->vulkan_buffer().storage_identity();
    const auto sink_storage =
        first->sink_device
            ? first->sink_device->vulkan_buffer().storage_identity()
            : output_storage;
    std::optional<bool> shared_candidate_alias;
    for (std::size_t index = 0; index < members.size(); ++index) {
      auto *value = members[index] ? members[index]->impl_.get() : nullptr;
      auto *candidate_write = candidates[index];
      if (!value)
        return reject_compiled("attention cohort member is absent");
      if (!candidate_write)
        return reject_compiled("candidate-write member is absent");
      const bool member_shared_alias = candidate_write->is_shared_alias();
      if (!shared_candidate_alias)
        shared_candidate_alias = member_shared_alias;
      else if (*shared_candidate_alias != member_shared_alias)
        return reject_compiled("candidate ownership differs within cohort");
      if (!member_shared_alias &&
          !candidate_write->ready_for_compiled_attention_write(first->runtime))
        return reject_compiled("candidate-write member is not compiled-ready");
      if (value->query_rows != rows && !member_strides)
        return reject_compiled("ragged attention requires shaped parameters");
      if (value->runtime != first->runtime)
        return reject_compiled("attention cohort runtime differs");
      if (value->activation != first->activation ||
          value->computation_mode != first->computation_mode ||
          value->block_format != first->block_format)
        return reject_compiled("attention cohort computation mode differs");
      if (value->compiled_rotary_dim != first->compiled_rotary_dim ||
          (first->compiled_rotary_dim &&
           (!value->rotary_query_device ||
            value->rotary_query_device->vulkan_buffer().storage_identity() !=
                rotary_storage ||
            value->rotary_query_base_offset !=
                first->rotary_query_base_offset +
                    member_offset(index, rotary_member_stride))))
        return reject_compiled("attention cohort rotary layout differs");
      if (!value->decode_block || !value->evaluation_owned_command ||
          value->decode_cohort || !value->decode_block_push)
        return reject_compiled("attention cohort member state is incompatible");
      if (value->decode_cohort_dispatch_deferred !=
              first->decode_cohort_dispatch_deferred ||
          value->dispatches.size() !=
              (value->decode_cohort_dispatch_deferred ? 0 : 1))
        return reject_compiled("attention cohort dispatch state differs");
      if (value->state != Impl::State::Prepared ||
          value->layer != first->layer || !value->gpu_authorization ||
          value->task_key_devices.empty() || value->task_value_devices.empty())
        return reject_compiled("attention cohort authority state differs");
      if (value->query_device->vulkan_buffer().storage_identity() !=
              query_storage ||
          value->output_device->vulkan_buffer().storage_identity() !=
              output_storage ||
          (value->sink_device
               ? value->sink_device->vulkan_buffer().storage_identity()
               : output_storage) != sink_storage)
        return reject_compiled("attention cohort backing storage differs");
      if (value->query_base_offset !=
              first->query_base_offset +
                  member_offset(index, query_member_stride) ||
          value->output_base_offset !=
              first->output_base_offset +
                  member_offset(index, output_member_stride))
        return reject_compiled(
            "attention cohort member offsets are not contiguous");
      if (value->compiled_sliding_window != first->compiled_sliding_window)
        return reject_compiled("attention cohort visibility differs");
      auto candidate = *value->decode_block_push;
      candidate.query_offset = base.query_offset;
      candidate.output_offset = base.output_offset;
      if (!first->sink_device)
        candidate.sink_offset = base.sink_offset;
      if (fixed_fallback_offsets) {
        candidate.key_offset = base.key_offset;
        candidate.value_offset = base.value_offset;
      }
      if (parameterized_intervals) {
        dynamic_intervals_differ |=
            candidate.token_count != base.token_count ||
            candidate.first_page_token != base.first_page_token ||
            candidate.key_offset != base.key_offset ||
            candidate.value_offset != base.value_offset;
        candidate.token_count = base.token_count;
        candidate.first_page_token = base.first_page_token;
        candidate.key_offset = base.key_offset;
        candidate.value_offset = base.value_offset;
      }
      if (member_strides) {
        dynamic_intervals_differ |=
            candidate.key_page_stride != base.key_page_stride ||
            candidate.value_page_stride != base.value_page_stride;
        candidate.key_page_stride = base.key_page_stride;
        candidate.value_page_stride = base.value_page_stride;
      }
      if (std::memcmp(&candidate, &base, sizeof(base)) != 0) {
        std::fprintf(stderr,
                     "attention cohort geometry: member=%zu base_key_stride=%u member_key_stride=%u base_value_stride=%u member_value_stride=%u base_key_dim=%u member_key_dim=%u base_value_dim=%u member_value_dim=%u\n",
                     index, base.key_page_stride, candidate.key_page_stride,
                     base.value_page_stride, candidate.value_page_stride,
                     base.key_dim, candidate.key_dim, base.value_dim,
                     candidate.value_dim);
        for (auto *entry : members) {
          const auto &member = *entry->impl_;
          const auto &geometry = *member.decode_block_push;
          const int owned = member.gpu_reservation->request_page_count(
              member.gpu_reservation->config().request);
          std::fprintf(
              stderr,
              "attention cohort interval: request=%llu layer=%d visible=%u "
              "first=%u owned_pages=%d horizon=%d fixed=%d\n",
              static_cast<unsigned long long>(
                  member.gpu_reservation->config().request.value),
              member.layer, geometry.token_count, geometry.first_page_token,
              owned,
              member.fixed_buffers
                  ? member.gpu_reservation->fixed_horizon_pages(member.layer)
                  : 0,
              static_cast<int>(bool(member.fixed_buffers)));
        }
        return reject_compiled("attention cohort static geometry differs");
      }
    }

    const bool writes_candidate = !*shared_candidate_alias;
    if (compiled_candidate_write)
      *compiled_candidate_write = writes_candidate;

    TensorHandle first_candidate_key;
    TensorHandle first_candidate_value;
    std::uint64_t candidate_key_storage = query_storage;
    std::uint64_t candidate_value_storage = output_storage;
    if (writes_candidate) {
      first_candidate_key = candidates.front()->compiled_key_source();
      first_candidate_value = candidates.front()->compiled_value_source();
      candidate_key_storage =
          first_candidate_key.storage()->vulkan_buffer().storage_identity();
      candidate_value_storage =
          first_candidate_value.storage()->vulkan_buffer().storage_identity();
      for (std::size_t index = 0; index < candidates.size(); ++index) {
        const auto member_rows = members[index]->impl_->query_rows;
        const auto &key = candidates[index]->compiled_key_source();
        const auto &value = candidates[index]->compiled_value_source();
        if (key.desc() !=
                TensorDesc(input_dtype, {static_cast<std::int64_t>(member_rows),
                                         base.kv_head_count, base.key_dim}) ||
            value.desc() !=
                TensorDesc(
                    input_dtype,
                    {static_cast<std::int64_t>(member_rows), base.kv_head_count,
                     static_cast<std::int64_t>(
                         encoded
                             ? first->compiled_rotary_dim.value_or(
                                   static_cast<std::size_t>(base.value_dim))
                             : base.value_row_stride / base.kv_head_count)}) ||
            key.storage()->vulkan_buffer().storage_identity() !=
                candidate_key_storage ||
            value.storage()->vulkan_buffer().storage_identity() !=
                candidate_value_storage ||
            tensor_handle_to_vulkan_buffer_range(key).offset_bytes !=
                tensor_handle_to_vulkan_buffer_range(first_candidate_key)
                        .offset_bytes +
                    source_bytes(
                        member_offset(index, candidate_key_member_stride),
                        "compiled candidate key member offset") ||
            tensor_handle_to_vulkan_buffer_range(value).offset_bytes !=
                tensor_handle_to_vulkan_buffer_range(first_candidate_value)
                        .offset_bytes +
                    source_bytes(
                        member_offset(index, candidate_value_member_stride),
                        "compiled candidate value member offset")) {
          std::fprintf(
              stderr,
              "compiled candidate layout: member=%zu key_offset=%zu "
              "expected_key=%zu value_offset=%zu expected_value=%zu "
              "key_dtype=%d value_dtype=%d key_stride=%zu value_stride=%zu\n",
              index, tensor_handle_to_vulkan_buffer_range(key).offset_bytes,
              tensor_handle_to_vulkan_buffer_range(first_candidate_key)
                      .offset_bytes +
                  source_bytes(
                      member_offset(index, candidate_key_member_stride),
                      "compiled candidate key member offset"),
              tensor_handle_to_vulkan_buffer_range(value).offset_bytes,
              tensor_handle_to_vulkan_buffer_range(first_candidate_value)
                      .offset_bytes +
                  source_bytes(
                      member_offset(index, candidate_value_member_stride),
                      "compiled candidate value member offset"),
              static_cast<int>(key.desc().dtype),
              static_cast<int>(value.desc().dtype), candidate_key_member_stride,
              candidate_value_member_stride);
          if (compiled)
            report_compiled_decode_unavailable(
                diagnostic_runtime,
                "candidate source rows are not one contiguous cohort");
          return false;
        }
      }
    }

    // The ordinary descriptor view is still bounded by each member's own
    // interval; using the first member's span can overrun a shorter peer.
    const auto member_spans = [&](const DecodeBlockPushConstants &push) {
      const auto last_absolute =
          checked_add(static_cast<std::size_t>(push.first_page_token),
                      static_cast<std::size_t>(push.token_count - 1),
                      "decode cohort last token");
      const auto last_page = last_absolute / push.tokens_per_page;
      const auto last_page_token = last_absolute % push.tokens_per_page;
      const auto key_elements = checked_add(
          checked_add(checked_mul(last_page, push.key_page_stride,
                                  "decode cohort key page span"),
                      checked_mul(last_page_token, push.key_row_stride,
                                  "decode cohort key row span"),
                      "decode cohort key span"),
          encoded ? static_cast<std::size_t>(push.key_row_stride)
                  : checked_mul(push.kv_head_count, push.key_dim,
                                "decode cohort key heads"),
          "decode cohort key span");
      const auto value_elements = checked_add(
          checked_add(checked_mul(last_page, push.value_page_stride,
                                  "decode cohort value page span"),
                      checked_mul(last_page_token, push.value_row_stride,
                                  "decode cohort value row span"),
                      "decode cohort value span"),
          push.value_row_stride, "decode cohort value span");
      return std::array{key_elements, value_elements};
    };

    std::array<vk::DescriptorBufferInfo, 32> key_infos;
    std::array<vk::DescriptorBufferInfo, 32> value_infos;
    std::array<std::uint64_t, 32> key_identities;
    std::array<std::uint64_t, 32> value_identities;
    for (std::size_t index = 0; index < key_infos.size(); ++index) {
      auto &value = *members[std::min(index, members.size() - 1)]->impl_;
      const auto [key_elements, value_elements] =
          member_spans(*value.decode_block_push);
      key_infos[index] = descriptor(
          value.task_key_devices.front()->vulkan_buffer(),
          float32_bytes(value.decode_block_push->key_offset,
                "decode cohort key offset"),
          float32_bytes(key_elements, "decode cohort keys"), *first->runtime);
      value_infos[index] = descriptor(
          value.task_value_devices.front()->vulkan_buffer(),
          float32_bytes(value.decode_block_push->value_offset,
                "decode cohort value offset"),
          float32_bytes(value_elements, "decode cohort values"), *first->runtime);
      key_identities[index] =
          value.task_key_devices.front()->vulkan_buffer().storage_identity();
      value_identities[index] =
          value.task_value_devices.front()->vulkan_buffer().storage_identity();
      const bool relative_offsets_differ =
          descriptor_relative_elements(key_infos[index],
                                       value.decode_block_push->key_offset,
                                       "decode cohort key relative offset") !=
              descriptor_relative_elements(
                  key_infos.front(), base.key_offset,
                  "decode cohort key relative offset") ||
          descriptor_relative_elements(value_infos[index],
                                       value.decode_block_push->value_offset,
                                       "decode cohort value relative offset") !=
              descriptor_relative_elements(
                  value_infos.front(), base.value_offset,
                  "decode cohort value relative offset");
      if (relative_offsets_differ && !parameterized_intervals &&
          !fixed_fallback_offsets)
        return false;
      // Compiled descriptors start at page zero and address each interval
      // through its parameter row. Ordinary descriptor-relative offsets need
      // not match, but they forbid a later downgrade to an ordinary cohort.
      dynamic_intervals_differ |=
          relative_offsets_differ && !fixed_fallback_offsets;
    }

    const auto current_descriptor = [&](const VulkanDeviceBuffer &buffer,
                                        std::size_t offset, std::size_t size) {
      return member_strides ? compiled_window_descriptor(buffer, offset, size,
                                                         *first->runtime)
                            : descriptor(buffer, offset, size, *first->runtime);
    };
    const auto query_info = current_descriptor(
        first->query_device->vulkan_buffer(),
        source_bytes(first->query_base_offset, "decode cohort query offset"),
        source_bytes(checked_mul(total_rows, query_member_stride / rows,
                                 "decode cohort queries"),
                     "decode cohort queries"));
    const auto rotary_info =
        first->compiled_rotary_dim
            ? current_descriptor(
                  first->rotary_query_device->vulkan_buffer(),
                  source_bytes(first->rotary_query_base_offset,
                               "decode cohort rotary offset"),
                  source_bytes(checked_mul(total_rows,
                                           rotary_member_stride / rows,
                                           "decode cohort rotary"),
                               "decode cohort rotary"))
            : query_info;
    const auto output_info = current_descriptor(
        first->output_device->vulkan_buffer(),
        float32_bytes(first->output_base_offset, "decode cohort output offset"),
        float32_bytes(checked_mul(total_rows, output_member_stride / rows,
                          "decode cohort output"),
              "decode cohort output"));
    const auto &sink_buffer = first->sink_device
                                  ? first->sink_device->vulkan_buffer()
                                  : first->output_device->vulkan_buffer();
    const auto sink_elements =
        first->sink_device ? static_cast<std::size_t>(base.query_head_count)
                           : output_member_stride;
    const auto sink_info = current_descriptor(
        sink_buffer, float32_bytes(base.sink_offset, "decode cohort sink offset"),
        float32_bytes(sink_elements, "decode cohort sinks"));

    // The generation-local coherent buffer carries only the changing visible
    // interval. The command remains part of the established evaluation
    // primary, so this step tests parameterized attention independently of a
    // second retained-command lifecycle.
    bool use_compiled = parameterized_intervals;
    if (compiled && !use_compiled)
      report_compiled_decode_unavailable(
          diagnostic_runtime,
          "parameter buffer or descriptor capability is incompatible");
    if (!writes_candidate && !use_compiled)
      return reject_compiled(
          "shared-KV attention requires the compiled parameter route");
    if (input_bytes != sizeof(float) && !use_compiled)
      return reject_compiled("reduced attention requires compiled resources");
    if (first->compiled_rotary_dim && !use_compiled)
      return reject_compiled(
          "latent attention requires the compiled parameter route");
    std::array<vk::DescriptorBufferInfo, 32> compiled_key_infos;
    std::array<vk::DescriptorBufferInfo, 32> compiled_value_infos;
    std::array<std::uint32_t, 32> compiled_key_base_bytes{};
    std::array<std::uint32_t, 32> compiled_value_base_bytes{};
    std::array<std::uint32_t, 32> compiled_member_capacities{};
    std::size_t compiled_token_capacity = 0;
    std::size_t required_token_capacity = 0;
    const char *compiled_interval_failure = "token capacity";
    if (use_compiled) {
      for (std::size_t index = 0; index < compiled_key_infos.size(); ++index) {
        if (index >= members.size()) {
          compiled_key_infos[index] = compiled_key_infos[members.size() - 1];
          compiled_value_infos[index] =
              compiled_value_infos[members.size() - 1];
          continue;
        }
        auto &value = *members[index]->impl_;
        const auto &key_buffer =
            value.task_key_devices.front()->vulkan_buffer();
        const auto &value_buffer =
            value.task_value_devices.front()->vulkan_buffer();
        // Visible tasks may begin after page zero in a sliding window. The
        // compiled shader still addresses absolute tokens, including writes.
        // Resolve the owned origin instead of treating visibility as storage
        // ownership; never infer it by subtracting into a peer's allocation.
        const auto prefix = value.gpu_reservation->strided_owner_prefix(value.layer);
        if (!prefix || prefix->origin->block->first_page != 0) {
          compiled_interval_failure = "owned KV has no strided prefix from token zero";
          use_compiled = false;
          break;
        }
        const auto &origin = prefix->origin;
        // The fixed registry places each request/layer at a nonzero offset
        // in a shared backing. Rebase each member's descriptor to its own
        // logical page zero; the compiled shader's static offset remains 0.
        const std::size_t key_begin =
            value.fixed_buffers ? origin->key_offset_bytes : 0;
        const std::size_t value_begin =
            value.fixed_buffers ? origin->value_offset_bytes : 0;
        const auto owner_unit_width = static_cast<std::size_t>(base.tokens_per_page);
        const auto visible_pages = 1 + static_cast<std::size_t>(
            value.gpu_authorization->candidate_end() - 1) / owner_unit_width;
        const auto key_page_bytes =
            float32_bytes(value.decode_block_push->key_page_stride,
                  "compiled decode key page stride");
        const auto value_page_bytes =
            float32_bytes(value.decode_block_push->value_page_stride,
                  "compiled decode value page stride");
        // A fixed-pool horizon can include compatible pages in another
        // backing after compaction or release. Bind only the contiguous part
        // of this origin's actual buffer; replay must rebuild before crossing
        // this descriptor's physical end.
        const auto retained_pages = std::min({prefix->references,
            addressable_kv_pages(key_buffer.size(), key_begin,
                                 key_page_bytes, origin->key_size_bytes),
            addressable_kv_pages(value_buffer.size(), value_begin,
                                 value_page_bytes, origin->value_size_bytes)});
        if (retained_pages < visible_pages) {
          compiled_interval_failure = "visible pages exceed descriptor backing";
          use_compiled = false;
          break;
        }
        // The reservation verified backing identity and both strides through
        // this prefix at publication. A single reference has no displacement.
        if (key_buffer.storage_identity() != origin->block->keys.storage_identity() ||
            value_buffer.storage_identity() != origin->block->values.storage_identity() ||
            (retained_pages > 1 && (key_page_bytes != prefix->key_stride ||
                                    value_page_bytes != prefix->value_stride))) {
          compiled_interval_failure = "current attention bindings differ from owned KV interval";
          use_compiled = false;
          break;
        }
        if (value.fixed_buffers) {
          const auto unit = value.logical_begin / owner_unit_width;
          const auto &visible = *value.decode_block_push;
          if (checked_add(key_begin,
                          checked_mul(unit, key_page_bytes, "compiled decode key offset"),
                          "compiled decode key offset") !=
                  float32_bytes(visible.key_offset, "compiled visible key offset") ||
              checked_add(value_begin,
                          checked_mul(unit, value_page_bytes, "compiled decode value offset"),
                          "compiled decode value offset") !=
                  float32_bytes(visible.value_offset, "compiled visible value offset")) {
            compiled_interval_failure = "owned KV origin stride differs";
            use_compiled = false;
            break;
          }
        }
        const auto fixed_extent = [&](std::size_t stride, std::size_t payload,
                                      const char *name) {
          return checked_add(checked_mul(retained_pages - 1, stride, name),
                             payload, name);
        };
        // Ordinary growth blocks retain their complete contiguous allocation.
        // A fixed registry likewise needs its complete horizon for a stable
        // retained descriptor. The visible task pages above must belong to
        // that backing, and the range below must fit its physical buffer.
        const auto key_range =
            value.fixed_buffers
                ? fixed_extent(key_page_bytes,
                               origin->key_size_bytes,
                               "compiled decode key extent")
                : static_cast<std::size_t>(key_buffer.size()) - key_begin;
        const auto value_range =
            value.fixed_buffers
                ? fixed_extent(value_page_bytes,
                               origin->value_size_bytes,
                               "compiled decode value extent")
                : static_cast<std::size_t>(value_buffer.size()) - value_begin;
        if (key_begin >= static_cast<std::size_t>(key_buffer.size()) ||
            value_begin >= static_cast<std::size_t>(value_buffer.size()) ||
            key_range >
                static_cast<std::size_t>(key_buffer.size()) - key_begin ||
            value_range >
                static_cast<std::size_t>(value_buffer.size()) - value_begin) {
          compiled_interval_failure = "descriptor range exceeds buffer";
          std::fprintf(stderr,
                       "compiled KV descriptor: key_begin=%zu key_range=%zu "
                       "key_size=%llu value_begin=%zu value_range=%zu "
                       "value_size=%llu pages=%zu\n",
                       key_begin, key_range,
                       static_cast<unsigned long long>(key_buffer.size()),
                       value_begin, value_range,
                       static_cast<unsigned long long>(value_buffer.size()),
                       retained_pages);
          use_compiled = false;
          break;
        }
        compiled_key_infos[index] =
            current_descriptor(key_buffer, key_begin, key_range);
        compiled_value_infos[index] =
            current_descriptor(value_buffer, value_begin, value_range);
        compiled_key_base_bytes[index] = descriptor_relative_elements(
            compiled_key_infos[index], key_begin, "compiled key base", 1);
        compiled_value_base_bytes[index] = descriptor_relative_elements(
            compiled_value_infos[index], value_begin, "compiled value base", 1);
        if (compiled_key_base_bytes[index] % sizeof(std::uint32_t) != 0 ||
            compiled_value_base_bytes[index] % sizeof(std::uint32_t) != 0) {
          compiled_interval_failure = "KV base is not word aligned";
          use_compiled = false;
          break;
        }
        // Each request owns its own descriptor interval. Comparing the
        // shortest peer's allocation with the longest peer's prefix rejects
        // valid heterogeneous cohorts (for example 21/32 and 39/48 tokens).
        const auto member_capacity =
            checked_mul(retained_pages,
                        static_cast<std::size_t>(base.tokens_per_page),
                        "compiled decode token capacity");
        if (member_capacity < static_cast<std::size_t>(
                                  value.gpu_authorization->candidate_end()) ||
            member_capacity > std::numeric_limits<std::uint32_t>::max()) {
          compiled_interval_failure = "member token capacity";
          compiled_token_capacity = member_capacity;
          use_compiled = false;
          break;
        }
        compiled_member_capacities[index] =
            u32(member_capacity, "compiled member token capacity");
        // The shared push describes the cohort maximum. Shader accesses are
        // additionally bounded by the current member's descriptor range.
        compiled_token_capacity =
            std::max(compiled_token_capacity, member_capacity);
      }
      for (const auto &member : members)
        required_token_capacity = std::max(
            required_token_capacity,
            static_cast<std::size_t>(member->impl_->gpu_authorization
                                         ->candidate_end()));
      use_compiled =
          use_compiled && compiled_token_capacity >= required_token_capacity &&
          compiled_token_capacity <= std::numeric_limits<std::uint32_t>::max();
      if (!use_compiled) {
        std::fprintf(stderr,
                     "compiled KV interval: reason=%s required_tokens=%zu bound_tokens=%zu first_token=%zu fixed=%d\n",
                     compiled_interval_failure,
                     required_token_capacity, compiled_token_capacity,
                     first->logical_begin,
                     static_cast<int>(bool(first->fixed_buffers)));
        report_compiled_decode_unavailable(
            diagnostic_runtime,
            "resident KV allocation cannot bind one compiled interval");
      }
    }
    if ((rows != 1 || first->compiled_rotary_dim || dynamic_intervals_differ ||
         input_bytes != sizeof(float)) &&
        !use_compiled)
      return reject_compiled(
          "independent attention intervals require compiled resources");

    const bool fixed_compiled =
        use_compiled && member_strides;
    // Fixed-table readers bound payload access by current member metadata.
    // Their recorded capacity can exceed physical runway without allocating
    // or reading those absent pages. Legacy descriptors retain their exact
    // physical bound until their remaining addressing path is reconciled.
    auto recorded_token_capacity = compiled_token_capacity;
    if (fixed_compiled) {
      recorded_token_capacity = 0;
      for (const auto *member : members) {
        const auto &value = *member->impl_;
        const auto tokens = static_cast<std::size_t>(
            value.gpu_authorization->candidate_end());
        const auto pages = checked::try_ceil_div(
            tokens, static_cast<std::size_t>(base.tokens_per_page));
        if (!pages)
          throw std::overflow_error("compiled attention page capacity");
        const auto capacity =
            value.gpu_reservation->attention_recording_capacity_pages(
                pages.value());
        recorded_token_capacity = std::max(
            recorded_token_capacity,
            checked_mul(capacity, base.tokens_per_page,
                        "compiled attention rounded capacity"));
      }
    }

    auto cohort = std::make_shared<Impl::DecodeCohort>();
    cohort->runtime = first->runtime;
    cohort->writes_candidate = writes_candidate;
    static_cast<DecodeBlockPushConstants &>(cohort->push) = base;
    cohort->push.query_offset = descriptor_relative_elements(
        query_info, first->query_base_offset,
        "decode cohort query relative offset", input_bytes);
    cohort->push.key_offset =
        descriptor_relative_elements(key_infos.front(), base.key_offset,
                                     "decode cohort key relative offset");
    cohort->push.value_offset =
        descriptor_relative_elements(value_infos.front(), base.value_offset,
                                     "decode cohort value relative offset");
    cohort->push.output_offset =
        descriptor_relative_elements(output_info, first->output_base_offset,
                                     "decode cohort output relative offset");
    cohort->push.sink_offset = descriptor_relative_elements(
        sink_info, base.sink_offset, "decode cohort sink relative offset");
    cohort->push.member_count = u32(members.size(), "decode cohort members");
    cohort->push.query_member_stride =
        u32(query_member_stride, "decode cohort query stride");
    cohort->push.output_member_stride =
        u32(output_member_stride, "decode cohort output stride");
    cohort->push.candidate_key_member_stride =
        u32(candidate_key_member_stride, "decode cohort candidate key stride");
    cohort->push.candidate_value_member_stride = u32(
        candidate_value_member_stride, "decode cohort candidate value stride");
    cohort->members = members.size();
    cohort->active_members = members.size();

    VulkanDispatchCorrelation correlation;
    correlation.command_generation = first->runtime->next_command_generation();
    correlation.request_identity = first->request.value;
    correlation.operation_identity = first->identity.operation;
    correlation.request_epoch = first->identity.request_epoch;
    correlation.physical_claim_identity = first->transaction;
    correlation.packed_rows = total_rows;
    correlation.logical_range_begin = first->logical_begin;
    correlation.logical_range_end = checked_add(
        first->logical_begin, base.token_count, "decode cohort logical range");
    // The tensor-addressed candidate owns one KV head and its four query
    // heads. All other compiled geometry retains the scalar head ownership.
    const int diagnostic_intdot = [] {
      const char *value = std::getenv("VULFORMER_M1V_ATTENTION_INTDOT");
      return value && std::strcmp(value, "1") == 0 ? 1
           : value && std::strcmp(value, "2") == 0 ? 2
           : value && std::strcmp(value, "3") == 0 ? 3
           : value && std::strcmp(value, "4") == 0 ? 4 : 0;
    }();
    // A diagnostic candidate override permits paired no-split/fixed-partition
    // measurements on the same binary. It does not change the public mode or
    // the default selector; an unrecognized value is treated as automatic.
    const auto candidate_parameters =
        first->gpu_reservation
            ? first->gpu_reservation->split_parameters()
            : VulkanAttentionSplitCandidateParameters{};
    const int diagnostic_split = candidate_parameters.forced_partitions;
    const bool forced_q10_matrix2 = diagnostic_intdot == 0 && [] {
      const char *value = std::getenv("VULFORMER_M1V_Q10_ATTENTION");
      return value && std::strcmp(value, "matrix2") == 0;
    }();
    const bool forced_q8_matrix2 = diagnostic_intdot == 0 && [] {
      const char *value = std::getenv("VULFORMER_M1V_Q8_ATTENTION");
      return value && std::strcmp(value, "matrix2") == 0;
    }();
    const auto &attention_capability = first->runtime->capability_snapshot();
    const bool llama_q10_shape =
        use_compiled && encoded &&
        first->block_format == KvBlockFormat::Q10_32_F32 &&
        first->computation_mode == ComputationMode::Performance &&
        first->activation.input ==
            VulkanActivationStorageImplementation::Float32 &&
        attention_capability.integer_dot &&
        attention_capability.subgroup_arithmetic &&
        attention_capability.subgroup_clustered &&
        attention_capability.subgroup_shuffle &&
        attention_capability.subgroup_size % 8 == 0 &&
        rows == 1 && !base.has_sink && base.score_transform == 0 &&
        base.key_dim == 128 && base.value_dim == 128 &&
        base.query_head_count == base.kv_head_count * 4 &&
        base.tokens_per_page == 16 && !first->compiled_rotary_dim;
    const bool automatic_llama_q10 =
        diagnostic_intdot == 0 && !forced_q10_matrix2 && llama_q10_shape;
    // The generic integer owner supports the actual Q8/Q10 geometry, including
    // Gemma's wider heads. The 128/GQA4 tile below is an optimization within
    // that representation, not the admission boundary for integer attention.
    const bool automatic_integer = diagnostic_intdot == 0 &&
        !(first->block_format == KvBlockFormat::Q8_32_F32
              ? forced_q8_matrix2 : forced_q10_matrix2);
    const bool intdot_shape =
        (diagnostic_intdot || automatic_integer) && use_compiled && encoded &&
        first->computation_mode == ComputationMode::Performance &&
        first->runtime->capability_snapshot().integer_dot &&
        first->activation.input ==
            VulkanActivationStorageImplementation::Float32 &&
        base.key_dim <= 512 && !first->compiled_rotary_dim;
    // Q8 KV is opt-in. Use the same constrained integer-dot tile on the
    // supported devices so its numerical path is independent of matrix2;
    // other geometries keep their existing compiled attention owner.
    const bool automatic_llama_q8 =
        diagnostic_intdot == 0 && !forced_q8_matrix2 &&
        use_compiled && encoded &&
        first->block_format == KvBlockFormat::Q8_32_F32 &&
        first->computation_mode == ComputationMode::Performance &&
        first->activation.input ==
            VulkanActivationStorageImplementation::Float32 &&
        attention_capability.integer_dot &&
        attention_capability.subgroup_arithmetic &&
        attention_capability.subgroup_clustered &&
        attention_capability.subgroup_shuffle &&
        attention_capability.subgroup_size % 8 == 0 &&
        rows == 1 && !base.has_sink && base.score_transform == 0 &&
        base.key_dim == 128 && base.value_dim == 128 &&
        base.query_head_count == base.kv_head_count * 4 &&
        base.tokens_per_page == 16 && !first->compiled_rotary_dim;
    const bool intdot_q8 =
        (intdot_shape || automatic_llama_q8) &&
        first->block_format == KvBlockFormat::Q8_32_F32;
    const bool intdot_q10 =
        (intdot_shape || automatic_llama_q10) &&
        first->block_format == KvBlockFormat::Q10_32_F32;
    const bool cooperative_shape =
        !intdot_shape && use_compiled && encoded &&
        first->computation_mode == ComputationMode::Performance &&
        first->runtime->capability_snapshot().cooperative_matrix_nv2 &&
        first->activation.input ==
            VulkanActivationStorageImplementation::Float32 &&
        base.key_dim == 128 && base.value_dim == 128 &&
        base.query_head_count == base.kv_head_count * 4 &&
        base.tokens_per_page == 16 && rows == 1 &&
        !first->compiled_rotary_dim && !base.has_sink &&
        base.score_transform == 0;
    const bool cooperative_q10 = cooperative_shape && forced_q10_matrix2 &&
        first->block_format == KvBlockFormat::Q10_32_F32;
    const bool cooperative_q8 = cooperative_shape &&
        forced_q8_matrix2 &&
        first->block_format == KvBlockFormat::Q8_32_F32;
    std::size_t maximum_visible_tokens = 0;
    for (const auto *member : members) {
      auto visible = static_cast<std::size_t>(
          member->impl_->decode_block_push->token_count);
      if (first->compiled_sliding_window)
        visible = std::min<std::size_t>(
            visible, first->compiled_sliding_window);
      maximum_visible_tokens = std::max(maximum_visible_tokens, visible);
    }
    // A fixed-table body is recorded for C, not for the exact valid end P.
    // Keep split selection constant within that capacity/window. Each shader
    // still clips actual work by current member visibility and treats empty
    // partitions as identity contributions; no padded KV is read or allocated.
    const auto split_selection_tokens = fixed_compiled
        ? first->compiled_sliding_window
              ? std::min<std::size_t>(recorded_token_capacity,
                                      first->compiled_sliding_window)
              : recorded_token_capacity
        : maximum_visible_tokens;
    // Startup charging and generation selection read one bounded candidate
    // vocabulary; a later device tuner can supply these values without a new
    // shader ABI or scratch owner.
    const auto base_workgroups = checked_mul(
        members.size(), static_cast<std::size_t>(base.query_head_count),
        "split attention base workgroups");
    // At short intervals, a sufficiently wide ordinary dispatch already
    // supplies workgroups without a second reduction. A longer interval can
    // still justify splitting that wider cohort. The bounded parameters are
    // experimental candidate inputs, not a claim of device-optimal tuning.
    const bool automatic_split_work =
        split_selection_tokens >=
            candidate_parameters.minimum_visible_tokens &&
        (base_workgroups <= candidate_parameters.maximum_base_workgroups ||
         split_selection_tokens >=
             4 * candidate_parameters.minimum_visible_tokens);
    const bool split_work = diagnostic_split > 0 || automatic_split_work;
    const bool specialized_split_work =
        diagnostic_split > 0 || automatic_split_work ||
        (members.size() == 1 &&
         base_workgroups <= candidate_parameters.maximum_base_workgroups);
    // Execution and optional allocation lookahead must use the same bounded
    // partition policy. A forced count stays fixed at both horizons.
    constexpr std::size_t kEncodedSplitPartitionLimit = 9;
    const auto split_count_at = [&](std::size_t tokens, std::size_t limit) {
      const auto automatic_partitions =
          1 + (std::max<std::size_t>(tokens, 1) - 1) /
                  candidate_parameters.tokens_per_partition;
      return u32(std::clamp<std::size_t>(
                     diagnostic_split > 0
                         ? static_cast<std::size_t>(diagnostic_split)
                         : automatic_partitions,
                     2, std::min(limit, candidate_parameters.maximum_partitions)),
                 "KV-axis split count");
    };
    const auto q8_split_count =
        split_count_at(split_selection_tokens, kEncodedSplitPartitionLimit);
    const auto generic_split_count = split_count_at(
        split_selection_tokens, candidate_parameters.maximum_partitions);
    std::shared_ptr<TensorStorage> q8_split_scratch;
    std::size_t q8_split_partial_bytes = 0;
    std::size_t q8_split_statistics_offset = 0;
    std::size_t q8_split_statistics_bytes = 0;
    const bool intdot_split_eligible =
        diagnostic_split != 0 &&
        (diagnostic_intdot == 2 || diagnostic_intdot == 3) &&
        (intdot_q8 || intdot_q10) &&
        (diagnostic_intdot != 3 || intdot_q8) &&
        // The matrix-free control has passed the page oracle on RTX. The
        // current A770 shader score disagrees with that oracle, so do not
        // select this diagnostic candidate there.
        first->runtime->capability_snapshot().cooperative_matrix_nv2 &&
        rows == 1 && !base.has_sink && base.score_transform == 0 &&
        base.value_dim <= 512 &&
        base.query_head_count == base.kv_head_count * 4 &&
        first->runtime->capability_snapshot().subgroup_arithmetic &&
        first->runtime->capability_snapshot().subgroup_size == 32;
    const bool llama_q8_eligible =
        diagnostic_split != 0 && specialized_split_work &&
        (diagnostic_intdot == 4 || automatic_llama_q8) && intdot_q8 &&
        rows == 1 && !base.has_sink && base.score_transform == 0 &&
        base.key_dim == 128 && base.value_dim == 128 &&
        base.query_head_count == base.kv_head_count * 4 &&
        base.tokens_per_page == 16 &&
        first->runtime->capability_snapshot().subgroup_arithmetic &&
        first->runtime->capability_snapshot().subgroup_size % 8 == 0;
    const bool llama_q10_eligible =
        diagnostic_split != 0 && specialized_split_work &&
        (diagnostic_intdot == 4 || automatic_llama_q10) &&
        llama_q10_shape;
    const bool generic_split_eligible =
        diagnostic_split != 0 && use_compiled &&
        (diagnostic_intdot == 0 ||
         (diagnostic_intdot == 1 && (intdot_q8 || intdot_q10))) &&
        first->computation_mode == ComputationMode::Performance &&
        first->activation.input ==
            VulkanActivationStorageImplementation::Float32 &&
        rows == 1 &&
        split_work &&
        !cooperative_q10 && !cooperative_q8 &&
        !llama_q8_eligible && !llama_q10_eligible;
    const auto requested_split_count =
        generic_split_eligible ? generic_split_count : q8_split_count;
    const bool wants_split_reader =
        (cooperative_q8 || intdot_split_eligible || llama_q8_eligible ||
         llama_q10_eligible || generic_split_eligible) &&
        (split_work || llama_q10_eligible) && first->gpu_reservation;
    if (wants_split_reader) {
      const auto alignment = std::max<std::size_t>(
          256, first->runtime->capability_snapshot()
                   .min_storage_buffer_offset_alignment);
      const auto scratch = VulkanAttentionSplitScratchLayout::plan(
          requested_split_count, members.size(), output_member_stride,
          base.query_head_count, alignment);
      q8_split_partial_bytes = scratch.partial_bytes;
      q8_split_statistics_offset = scratch.statistics_offset;
      q8_split_statistics_bytes = scratch.statistics_bytes;
      // A settled compiled generation may keep its lease for replay. A
      // covering cohort still holds another shared reference while its GPU
      // reader is live, in which case a distinct range is required.
      if (compiled && compiled->impl_ &&
          compiled->impl_.use_count() == 1 &&
          compiled->impl_->recording->runtime == first->runtime &&
          compiled->impl_->recording->push.member_count == members.size() &&
          compiled->impl_->split_scratch &&
          compiled->impl_->split_scratch->capacity_bytes() >=
              scratch.total_bytes)
        q8_split_scratch = compiled->impl_->split_scratch;
      if (!q8_split_scratch && members.size() == 1)
        q8_split_scratch = first->gpu_reservation
            ->try_request_attention_workspace_storage(scratch.total_bytes);
      if (!q8_split_scratch) {
        // Price scratch for the KV runway already retained by these owners.
        // This does not enlarge KV or change this invocation's partition count.
        // A saturated sliding window needs no additional context-sized scratch.
        auto retained_tokens = split_selection_tokens;
        for (const auto *member : members) {
          const auto &value = *member->impl_;
          if (!value.gpu_reservation->uses_fixed_buffers())
            continue;
          const auto pages = value.gpu_reservation->fixed_horizon_pages(value.layer);
          if (pages > 0)
            retained_tokens = std::max(retained_tokens,
                checked_mul(static_cast<std::size_t>(pages),
                            static_cast<std::size_t>(base.tokens_per_page),
                            "split workspace retained KV horizon"));
        }
        if (first->compiled_sliding_window)
          retained_tokens = std::min<std::size_t>(
              retained_tokens, first->compiled_sliding_window);
        const auto preferred_scratch = VulkanAttentionSplitScratchLayout::plan(
            split_count_at(retained_tokens,
                generic_split_eligible ? candidate_parameters.maximum_partitions
                                       : kEncodedSplitPartitionLimit),
            members.size(), output_member_stride, base.query_head_count, alignment);
        q8_split_scratch = first->gpu_reservation
            ->try_prepared_split_attention_workspace_storage(
                scratch.total_bytes, preferred_scratch.total_bytes);
      }
      if (q8_split_scratch &&
          attention_workspace_checks.load(std::memory_order_relaxed))
        check_attention_workspace_range(*first, q8_split_scratch,
                                        scratch.total_bytes, members.size());
      // The reduction shader indexes both bindings from element zero. A
      // pooled subrange with an unaligned base would instead expose a prefix
      // through descriptor()'s alignment-down rule, so keep the scalar
      // candidate for that physical allocation.
      if (q8_split_scratch &&
          q8_split_scratch->vulkan_base_offset_bytes() % alignment != 0)
        q8_split_scratch.reset();
    }
    const bool tiled_prefill =
        fixed_compiled && !encoded && !first->compiled_rotary_dim &&
        first->computation_mode == ComputationMode::Performance &&
        first->activation.input == VulkanActivationStorageImplementation::Float32 &&
        supports_tiled_prefill_attention(attention_capability, rows,
                                         base.query_head_count, base.key_dim,
                                         base.value_dim);
    // The tensor-addressing ABI requires a 16-byte aligned K/V and activation
    // origin. Current per-head and member shifts are multiples of that ABI
    // granularity because the qualified head width is 128 Float32 channels.
    constexpr auto tensor_alignment = 16u;
    const bool matrix_prefill = tiled_prefill && !base.has_sink &&
        base.score_transform == 0 && base.tokens_per_page == 16 &&
        supports_matrix_prefill_attention(attention_capability, rows) &&
        [&] {
          for (std::size_t index = 0; index < members.size(); ++index) {
            const auto &member = *members[index]->impl_;
            const auto aligned = [](const auto &buffer, auto origin) {
              return (buffer.device_address() + origin) % tensor_alignment == 0;
            };
            if (!aligned(member.query_device->vulkan_buffer(),
                         member.query_base_offset * sizeof(float)) ||
                !aligned(member.output_device->vulkan_buffer(),
                         member.output_base_offset * sizeof(float)) ||
                !aligned(member.task_key_devices.front()->vulkan_buffer(),
                         compiled_key_infos[index].offset +
                             compiled_key_base_bytes[index]) ||
                !aligned(member.task_value_devices.front()->vulkan_buffer(),
                         compiled_value_infos[index].offset +
                             compiled_value_base_bytes[index]))
              return false;
          }
          return true;
        }();
    const auto prefill_kernel = matrix_prefill
        ? VulkanKernelId::PagedKvCompiledPrefillMatrixFloat32
        : VulkanKernelId::PagedKvCompiledPrefillTiledFloat32;
    const auto prefill_groups = matrix_prefill
        ? rows / kPrefillAttentionMatrixRows +
              (rows % kPrefillAttentionMatrixRows != 0)
        : tiled_prefill_row_groups(rows);
    const bool cooperative_q8_split = cooperative_q8 && bool(q8_split_scratch);
    const bool llama_q8 = llama_q8_eligible && bool(q8_split_scratch);
    const bool llama_q10 = llama_q10_eligible && bool(q8_split_scratch);
    const bool intdot_split =
        (intdot_split_eligible || llama_q8 || llama_q10) &&
        bool(q8_split_scratch);
    const bool scalar_tile = intdot_split && diagnostic_intdot == 3;
    const bool generic_split =
        generic_split_eligible && bool(q8_split_scratch);
    if (prepare_vulkan_dispatch(
            first->runtime,
            vulkan_kernel_identity(
                cooperative_q10
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q10
                : cooperative_q8_split
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8Split
                : cooperative_q8
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8
                : scalar_tile
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8ScalarTile
                : llama_q8
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortLlamaQ8
                : llama_q10
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortLlamaQ10
                : intdot_split && intdot_q8
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8IntDotSplit
                : intdot_split && intdot_q10
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ10IntDotSplit
                : intdot_q8
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8IntDot
                : intdot_q10
                    ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ10IntDot
                : generic_split
                    ? encoded
                          ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortSplitFloat32
                          : VulkanKernelId::PagedKvCompiledDecodeCohortSplitFloat32
                : tiled_prefill
                    ? prefill_kernel
                : use_compiled
                    ? encoded ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortFloat32
                              : VulkanKernelId::PagedKvCompiledDecodeCohortFloat32
                    : VulkanKernelId::PagedKvDecodeCohortFloat32),
            {cooperative_q10 || cooperative_q8 || intdot_split
                 ? base.kv_head_count : base.query_head_count,
             u32(members.size(), "decode cohort groups"),
             cooperative_q8_split || intdot_split || generic_split
                 ? requested_split_count
                 : u32(tiled_prefill ? prefill_groups : rows,
                       "attention query row groups")},
            correlation,
            cohort->dispatch) != VulkanDispatchPrepareStatus::Prepared)
      return false;
    cohort->dispatch.set_transformer_stage(
        VulkanTransformerStage::FusedAttention);

    if (use_compiled) {
      if (writes_candidate) {
        auto write_correlation = correlation;
        write_correlation.command_generation =
            first->runtime->next_command_generation();
        if (prepare_vulkan_dispatch(
                first->runtime,
                vulkan_kernel_identity(
                    encoded
                        ? VulkanKernelId::PagedKvCompiledEncodedDecodeCandidateWriteFloat32
                        : VulkanKernelId::PagedKvCompiledDecodeCandidateWriteFloat32),
                {u32(members.size(), "compiled decode write groups"),
                 u32(rows, "candidate rows"), 1},
                write_correlation, cohort->candidate_write_dispatch) !=
            VulkanDispatchPrepareStatus::Prepared) {
          cohort->dispatch.cancel_before_submission();
          return false;
        }
        cohort->candidate_write_dispatch.set_transformer_stage(
            VulkanTransformerStage::FusedAttention);
      }
      auto candidate = compiled->impl_;
      std::array<vk::DescriptorBufferInfo, kCompiledDecodeCohortDescriptorCount>
          compiled_infos;
      std::array<std::uint64_t, kCompiledDecodeCohortDescriptorCount>
          compiled_identities;
      compiled_infos[0] = query_info;
      compiled_identities[0] = query_storage;
      std::copy(compiled_key_infos.begin(), compiled_key_infos.end(),
                compiled_infos.begin() + 1);
      std::copy(key_identities.begin(), key_identities.end(),
                compiled_identities.begin() + 1);
      std::copy(compiled_value_infos.begin(), compiled_value_infos.end(),
                compiled_infos.begin() + 33);
      std::copy(value_identities.begin(), value_identities.end(),
                compiled_identities.begin() + 33);
      compiled_infos[65] = output_info;
      compiled_infos[66] = sink_info;
      compiled_identities[65] = output_storage;
      compiled_identities[66] = sink_buffer.storage_identity();
      compiled_infos[67] = descriptor(
          parameters->storage()->vulkan_buffer(),
          tensor_handle_to_vulkan_buffer_range(*parameters).offset_bytes,
          parameters->desc().byte_size, *first->runtime);
      compiled_identities[67] =
          parameters->storage()->vulkan_buffer().storage_identity();
      if (writes_candidate) {
        compiled_infos[68] = current_descriptor(
            first_candidate_key.storage()->vulkan_buffer(),
            tensor_handle_to_vulkan_buffer_range(first_candidate_key)
                .offset_bytes,
            source_bytes(checked_mul(total_rows,
                                     candidate_key_member_stride / rows,
                                     "compiled candidate key span"),
                         "compiled candidate key span"));
        compiled_infos[69] = current_descriptor(
            first_candidate_value.storage()->vulkan_buffer(),
            tensor_handle_to_vulkan_buffer_range(first_candidate_value)
                .offset_bytes,
            source_bytes(checked_mul(total_rows,
                                     candidate_value_member_stride / rows,
                                     "compiled candidate value span"),
                         "compiled candidate value span"));
      } else {
        // The attention pipeline retains one descriptor topology across
        // ordinary and shared-KV layers. Shared layers never execute the
        // candidate writer, so stable query/output descriptors are inert
        // placeholders for its two source-only bindings.
        compiled_infos[68] = query_info;
        compiled_infos[69] = output_info;
      }
      compiled_identities[68] = candidate_key_storage;
      compiled_identities[69] = candidate_value_storage;
      compiled_infos[70] = rotary_info;
      compiled_identities[70] = rotary_storage;
      const auto writer_infos = compiled_infos;
      const auto split_descriptor = [&](std::size_t offset, std::size_t size) {
        return member_strides
                   ? compiled_window_summary_descriptor(
                         *q8_split_scratch, offset, size, *first->runtime)
                   : summary_descriptor(*q8_split_scratch, offset, size,
                                        *first->runtime);
      };
      if (cooperative_q8_split || intdot_split) {
        compiled_infos[65] = split_descriptor(0, q8_split_partial_bytes);
        compiled_infos[66] = split_descriptor(q8_split_statistics_offset,
                                              q8_split_statistics_bytes);
        compiled_infos[70] = output_info;
        const auto scratch_identity =
            q8_split_scratch->vulkan_buffer().storage_identity();
        compiled_identities[65] = scratch_identity;
        compiled_identities[66] = scratch_identity;
        compiled_identities[70] = output_storage;
      }
      if (generic_split) {
        compiled_infos[65] = split_descriptor(0, q8_split_partial_bytes);
        compiled_infos[68] = split_descriptor(q8_split_statistics_offset,
                                              q8_split_statistics_bytes);
        compiled_infos[69] = output_info;
        const auto scratch_identity =
            q8_split_scratch->vulkan_buffer().storage_identity();
        compiled_identities[65] = scratch_identity;
        compiled_identities[68] = scratch_identity;
        compiled_identities[69] = output_storage;
      }
      CompiledDecodeCohortPushConstants static_push{};
      static_cast<DecodeCohortPushConstants &>(static_push) = cohort->push;
      static_push.query_rows = u32(rows, "compiled query rows");
      // A subcohort borrows its row in the existing parameter bank. Descriptor
      // alignment must not redirect it to another member's visible prefix.
      const auto parameter_bank_offset =
          fixed_compiled ? 0u
                         : descriptor_relative_elements(
                               compiled_infos[67],
                               tensor_handle_to_vulkan_buffer_range(*parameters)
                                       .offset_bytes /
                                   sizeof(std::uint32_t),
                               "compiled parameter relative offset");
      static_push.parameter_offset =
          u32(parameter_bank_offset + parameter_row * 4,
              "compiled parameter selected row");
      if (member_strides) {
        // Zero cannot be a physical stride. It selects the checked static
        // table in this same descriptor; value_page_stride holds its offset.
        static_push.key_page_stride = 0;
        static_push.value_page_stride =
            u32(parameter_bank_offset + stride_word + record_row_word,
                "compiled stride table");
      }
      static_push.rotary_key_dim =
          u32(first->compiled_rotary_dim.value_or(0), "compiled rotary dim");
      static_push.rotary_query_offset =
          encoded && !first->compiled_rotary_dim
              ? static_cast<std::uint32_t>(*first->block_format)
          : first->compiled_rotary_dim
              ? descriptor_relative_elements(
                    rotary_info, first->rotary_query_base_offset,
                    "compiled rotary relative offset", input_bytes)
              : 0;
      if (encoded && first->compiled_rotary_dim)
        static_push.sink_offset =
            static_cast<std::uint32_t>(*first->block_format);
      if (cooperative_q8_split || intdot_split) {
        static_push.score_transform = q8_split_count;
        static_push.output_offset = descriptor_relative_elements(
            compiled_infos[65],
            q8_split_scratch->vulkan_base_offset_bytes() / sizeof(float),
            "Q8 split partial offset");
        static_push.sink_offset = descriptor_relative_elements(
            compiled_infos[70], first->output_base_offset,
            "Q8 split final output offset");
      }
      static_push.rotary_query_member_stride =
          u32(rotary_member_stride, "compiled rotary member stride");
      if (writes_candidate) {
        static_push.candidate_key_source_offset = descriptor_relative_elements(
            writer_infos[68],
            tensor_handle_to_vulkan_buffer_range(first_candidate_key)
                    .offset_bytes /
                input_bytes,
            "compiled candidate key relative offset", input_bytes);
        static_push.candidate_value_source_offset =
            descriptor_relative_elements(
                writer_infos[69],
                tensor_handle_to_vulkan_buffer_range(first_candidate_value)
                        .offset_bytes /
                    input_bytes,
                "compiled candidate value relative offset", input_bytes);
      }
      static_push.token_count =
          u32(recorded_token_capacity, "compiled decode token capacity");
      // In compiled shaders this otherwise unused static interval field is
      // the layer's sliding window. Ordinary decode keeps its page offset.
      static_push.first_page_token = first->compiled_sliding_window;
      static_push.key_offset = static_push.value_offset = 0;
      if (fixed_compiled) {
        const VulkanBufferSlice bank{
            first->runtime->place(), parameters->storage()->vulkan_buffer(),
            tensor_handle_to_vulkan_buffer_range(*parameters).offset_bytes,
            parameters->desc().byte_size};
        const auto root = attention_operand_address(bank, sizeof(std::uint32_t));
        static_push.key_offset = root[0];
        static_push.value_offset = root[1];
      }
      if (parameter_root) {
        if (!fixed_compiled || !member_strides ||
            parameter_root->size_bytes != 2 * sizeof(vk::DeviceAddress) ||
            parameter_root->buffer.runtime() != first->runtime)
          throw std::invalid_argument("compiled parameter root requires a shaped bank");
        const auto root = attention_operand_address(*parameter_root, sizeof(std::uint32_t));
        static_push.key_offset = root[0];
        static_push.value_offset = root[1];
      }
      auto writer_push = static_push;
      // The writer does not consume output_offset. The rotary-query word
      // carries the encoded KV format for ordinary attention and must stay
      // unchanged. Address a status cell unique to this layer and member.
      writer_push.output_offset = member_strides
                                      ? u32(parameter_bank_offset + status_word,
                                            "compiled writer status table")
                                      : 0;
      std::array<vk::DeviceAddress, 2> current_parameter_root_values{};
      if (parameter_root) {
        const auto header_word = parameter_row * 4;
        current_parameter_root_values = {
            parameters->storage()->vulkan_buffer().device_address() +
                tensor_handle_to_vulkan_buffer_range(*parameters).offset_bytes +
                header_word * sizeof(std::uint32_t),
            u32(stride_word + record_row_word - header_word,
                "compiled current table origin")};
        // Both roots and the table/status origins now belong to this invocation.
        // Geometry stays in the secondary; the same body can serve another row
        // or layer without capturing that row's parameter-bank location.
        static_push.parameter_offset = writer_push.parameter_offset = 0;
        static_push.value_page_stride = writer_push.value_page_stride = 0;
        writer_push.output_offset = 0;
      }
      if (generic_split) {
        static_push.output_offset = descriptor_relative_elements(
            compiled_infos[65],
            q8_split_scratch->vulkan_base_offset_bytes() / sizeof(float),
            "split partial offset");
        static_push.split_count = requested_split_count;
        static_push.split_final_output_offset =
            descriptor_relative_elements(
                compiled_infos[69], first->output_base_offset,
                "split final output offset");
      }
      const auto current_query_offset = static_push.query_offset;
      const auto current_output_offset = static_push.output_offset;
      const auto current_rotary_query_offset = static_push.rotary_query_offset;
      const auto current_split_statistics_offset =
          cooperative_q8_split || intdot_split || generic_split
              ? descriptor_relative_elements(
                    compiled_infos[generic_split ? 68 : 66],
                    checked_add(q8_split_scratch->vulkan_base_offset_bytes(),
                                q8_split_statistics_offset,
                                "split statistics base") /
                        sizeof(float),
                    "split statistics offset")
              : 0;
      const auto current_split_final_offset =
          generic_split ? static_push.split_final_output_offset
          : cooperative_q8_split || intdot_split ? static_push.sink_offset
                                                 : 0;
      const auto current_sink_offset =
          base.has_sink ? cohort->push.sink_offset : 0;
      const auto current_candidate_key_source_offset =
          writer_push.candidate_key_source_offset;
      const auto current_candidate_value_source_offset =
          writer_push.candidate_value_source_offset;
      if (member_strides) {
        // The shaped parameter record supplies these current roots. Keep the
        // retained push geometry independent of their physical positions;
        // invocation pins are refreshed separately from recording lookup.
        static_push.score_scale = writer_push.score_scale = 0.0f;
        static_push.score_transform_parameter =
            writer_push.score_transform_parameter = 0.0f;
        static_push.query_offset = 0;
        if (static_push.rotary_key_dim != 0) {
          static_push.rotary_query_offset = 0;
          writer_push.rotary_query_offset = 0;
        }
        static_push.output_offset = 0;
        if (generic_split)
          static_push.split_final_output_offset = 0;
        if (cooperative_q8_split || intdot_split || base.has_sink)
          static_push.sink_offset = 0;
        writer_push.query_offset = 0;
        if (writes_candidate) {
          writer_push.candidate_key_source_offset = 0;
          writer_push.candidate_value_source_offset = 0;
          if (!(cooperative_q8_split || intdot_split || generic_split)) {
            static_push.candidate_key_source_offset = 0;
            static_push.candidate_value_source_offset = 0;
          }
        }
      }
      bool build = !candidate;
      if (candidate) {
        std::lock_guard compiled_lock(candidate->mutex);
        // The shaped fixed-table ABI carries each current physical extent in
        // its parameter row. Extra retained runway therefore does not change
        // a recording whose capacity still covers every current valid end.
        // Compare the entire body at that capacity; changed kernels, splits,
        // banks or other geometry still require a new recording. On a miss,
        // retain the newly planned capacity rather than inheriting this one.
        auto comparable_push = static_push;
        auto comparable_writer_push = writer_push;
        if (fixed_compiled &&
            candidate->recording->push.token_count >= required_token_capacity) {
          comparable_push.token_count = candidate->recording->push.token_count;
          comparable_writer_push.token_count = candidate->recording->push.token_count;
        }
        const auto key = compiled_decode_compute_key(
            first->computation_mode, first->activation,
            comparable_push, comparable_writer_push,
            {writes_candidate, cooperative_q10, cooperative_q8,
             cooperative_q8_split, intdot_q8, intdot_q10, intdot_split,
             llama_q8, llama_q10, scalar_tile, generic_split,
             parameter_root != nullptr, tiled_prefill, matrix_prefill});
        // Current owner authorization remains separate from recorded compute.
        // A later command cache must not retain these invocation storage pins.
        bool matches =
            candidate->recording->runtime == first->runtime &&
            candidate->parameters.storage() == parameters->storage() &&
            candidate->parameters.offset_bytes() ==
                tensor_handle_to_vulkan_buffer_range(*parameters)
                    .offset_bytes &&
            candidate->parameter_root_values == current_parameter_root_values &&
            candidate->split_scratch == q8_split_scratch &&
            candidate->compute_key() == key;
        if (matches) {
          static_push = comparable_push;
          writer_push = comparable_writer_push;
        } else {
          candidate.reset();
          build = true;
        }
      }
      if (build && fixed_compiled && compiled->cache_) {
        auto &cache = *compiled->cache_;
        const std::array<bool, 14> topology{
            writes_candidate, cooperative_q10, cooperative_q8,
            cooperative_q8_split, intdot_q8, intdot_q10, intdot_split,
            llama_q8, llama_q10, scalar_tile, generic_split,
            parameter_root != nullptr, tiled_prefill, matrix_prefill};
        auto encoding = compiled_attention_recording_encoding(
            first->computation_mode, first->activation, static_push, writer_push,
            topology);
        const bool found = cache.select_attention(
            *first->runtime,
            {{reinterpret_cast<std::uintptr_t>(first->runtime.get()),
              SingleGpuRetainedCommandCache::RecordingKind::CompiledAttention,
              std::move(encoding)},
             required_token_capacity},
            [](const auto &record) { return record.recorded; },
            [&](const auto &record) {
              candidate = std::make_shared<SingleGpuCompiledDecodeAttention::Impl>(record);
            });
        if (found) {
          static_push = candidate->recording->push;
          writer_push = candidate->recording->writer_push;
          build = false;
        }
      }
      if (!candidate)
        candidate = std::make_shared<SingleGpuCompiledDecodeAttention::Impl>();
      std::lock_guard compiled_lock(candidate->mutex);
      // A cache hit imports only immutable recording resources. These current
      // pins remain owned by the new generation and its covering cohort.
      candidate->parameters = *parameters;
      candidate->parameter_root = parameter_root
          ? std::optional<VulkanBufferSlice>(*parameter_root) : std::nullopt;
      candidate->parameter_root_values = current_parameter_root_values;
      candidate->split_scratch = q8_split_scratch;

      auto *parameter_words = reinterpret_cast<std::uint32_t *>(
          parameters->storage()->vulkan_buffer().persistent_mapped_data() +
          tensor_handle_to_vulkan_buffer_range(*parameters).offset_bytes);
      for (std::size_t index = 0; index < members.size(); ++index) {
        const auto &member = *members[index]->impl_;
        const auto &push = *member.decode_block_push;
        if (member_strides) {
          // The shaped ABI keeps status in its per-layer tail. Its fourth
          // header word can therefore carry immutable query geometry; legacy
          // four-word parameters retain that word as their nonfinite status.
          parameter_words[(parameter_row + index) * 4 + 3] =
              u32(member.query_rows, "query rows");
          const auto record =
              stride_word + record_row_word + index * record_words;
          parameter_words[record] = push.key_page_stride;
          parameter_words[record + 1] = push.value_page_stride;
          const auto pointer = [&](const VulkanDeviceBuffer &buffer,
                                   const vk::DescriptorBufferInfo &selected,
                                   std::uint32_t relative,
                                   std::size_t element_bytes,
                                   const char *name) {
            return fixed_compiled
                ? compiled_operand_address(buffer, selected, relative, element_bytes, name)
                : AttentionPointerWords{0, relative};
          };
          const auto &query_buffer = first->query_device->vulkan_buffer();
          const auto &output_buffer = first->output_device->vulkan_buffer();
          const auto &candidate_key_buffer = writes_candidate
              ? first_candidate_key.storage()->vulkan_buffer() : query_buffer;
          const auto &candidate_value_buffer = writes_candidate
              ? first_candidate_value.storage()->vulkan_buffer() : output_buffer;
          const bool split = cooperative_q8_split || intdot_split || generic_split;
          const auto query_pointer = pointer(query_buffer, query_info,
              current_query_offset, input_bytes, "query");
          const auto output_pointer = pointer(
              split ? q8_split_scratch->vulkan_buffer() : output_buffer,
              split ? compiled_infos[65] : output_info,
              current_output_offset, sizeof(float), "output");
          const auto candidate_key_pointer = pointer(candidate_key_buffer, writer_infos[68],
              writes_candidate ? current_candidate_key_source_offset : 0,
              input_bytes, "candidate key");
          const auto candidate_value_pointer = pointer(candidate_value_buffer, writer_infos[69],
              writes_candidate ? current_candidate_value_source_offset : 0,
              input_bytes, "candidate value");
          const auto key_pointer = fixed_compiled
              ? compiled_operand_address(member.task_key_devices.front()->vulkan_buffer(),
                    compiled_key_infos[index], compiled_key_base_bytes[index], 1, "key interval")
              : AttentionPointerWords{u32(index, "compiled KV index"), compiled_key_base_bytes[index]};
          const auto value_pointer = fixed_compiled
              ? compiled_operand_address(member.task_value_devices.front()->vulkan_buffer(),
                    compiled_value_infos[index], compiled_value_base_bytes[index], 1, "value interval")
              : AttentionPointerWords{u32(index, "compiled KV index"), compiled_value_base_bytes[index]};
          const auto rotary_pointer = pointer(first->compiled_rotary_dim
              ? first->rotary_query_device->vulkan_buffer() : query_buffer,
              rotary_info, current_rotary_query_offset, input_bytes, "rotary query");
          const auto sink_pointer = pointer(sink_buffer, sink_info,
              current_sink_offset, sizeof(float), "sink");
          const auto split_statistics_pointer = pointer(
              split ? q8_split_scratch->vulkan_buffer() : sink_buffer,
              compiled_infos[generic_split ? 68 : 66], current_split_statistics_offset,
              sizeof(float), "split statistics");
          const auto split_final_pointer = pointer(split ? output_buffer : candidate_value_buffer,
              compiled_infos[cooperative_q8_split || intdot_split ? 70 : 69],
              current_split_final_offset, sizeof(float), "split final");
          parameter_words[record + 3] = query_pointer[1];
          parameter_words[record + 4] = output_pointer[1];
          parameter_words[record + 5] = rotary_pointer[1];
          parameter_words[record + 6] = candidate_key_pointer[1];
          parameter_words[record + 7] = candidate_value_pointer[1];
          parameter_words[record + 8] = key_pointer[1];
          parameter_words[record + 9] = value_pointer[1];
          parameter_words[record + 10] = compiled_member_capacities[index];
          parameter_words[record + 11] =
              split_statistics_pointer[1];
          parameter_words[record + 12] = split_final_pointer[1];
          parameter_words[record + 13] = sink_pointer[1];
          parameter_words[record + 14] = query_pointer[0];
          parameter_words[record + 15] = output_pointer[0];
          parameter_words[record + 16] = candidate_key_pointer[0];
          parameter_words[record + 17] = candidate_value_pointer[0];
          parameter_words[record + 18] = key_pointer[0];
          parameter_words[record + 19] = value_pointer[0];
          parameter_words[record + 20] = rotary_pointer[0];
          parameter_words[record + 21] = sink_pointer[0];
          parameter_words[record + 22] =
              split_statistics_pointer[0];
          parameter_words[record + 23] = split_final_pointer[0];
          parameter_words[record + CompiledAttentionParameterLayout::score_scale_word] =
              std::bit_cast<std::uint32_t>(push.score_scale);
          parameter_words[record + CompiledAttentionParameterLayout::score_parameter_word] =
              std::bit_cast<std::uint32_t>(push.score_transform_parameter);
        }
        const auto header = (parameter_row + index) * 4;
        parameter_words[header] = 0;
        parameter_words[header + 1] =
            u32(checked_add(member.logical_begin, push.token_count,
                            "compiled decode prefix"),
                "compiled decode prefix");
        parameter_words[member_strides ? status_word + index * record_words
                                       : header + 3] = 0;
      }

      if (build) {
        const auto record_begin = execution_diagnostic_timing_enabled()
            ? execution_diagnostic_now_nanoseconds() : 0;
        candidate->recording->runtime = first->runtime;
        candidate->recording->command_generation =
            first->runtime->next_command_generation();
        candidate->recording->computation_mode = first->computation_mode;
        candidate->recording->activation = first->activation;
        candidate->recording->push = static_push;
        candidate->recording->writer_push = writer_push;
        candidate->recording->indirect_parameters = parameter_root != nullptr;
        candidate->recording->writes_candidate = writes_candidate;
        candidate->recording->cooperative_q10 = cooperative_q10;
        candidate->recording->cooperative_q8 = cooperative_q8;
        candidate->recording->cooperative_q8_split = cooperative_q8_split;
        candidate->recording->intdot_q8 = intdot_q8;
        candidate->recording->intdot_q10 = intdot_q10;
        candidate->recording->intdot_split = intdot_split;
        candidate->recording->llama_q8 = llama_q8;
        candidate->recording->llama_q10 = llama_q10;
        candidate->recording->scalar_tile = scalar_tile;
        candidate->recording->generic_split = generic_split;
        candidate->recording->tiled_prefill = tiled_prefill;
        candidate->recording->matrix_prefill = matrix_prefill;
        const auto correctness =
            first->computation_mode == ComputationMode::Correctness;
        const bool specialized_q10 =
            encoded && !correctness &&
            first->activation.input ==
                VulkanActivationStorageImplementation::Float32 &&
            first->block_format == KvBlockFormat::Q10_32_F32;
        const bool fixed_fp16 = first->activation.input ==
            VulkanActivationStorageImplementation::Float16Storage;
        const bool fixed_bf16 = first->activation.input ==
                VulkanActivationStorageImplementation::BFloat16Float32Fallback ||
            first->activation.input ==
                VulkanActivationStorageImplementation::BFloat16Native;
        if (fixed_compiled) {
          constexpr std::uint32_t fixed_count = 0;
          const std::array specialization{
              VulkanComputeSpecializationConstant(12, parameter_root ? 1u : 0u)};
          // The fixed reader and writer have distinct F32/F16/BF16 bytecode.
          // Include that selected input storage in the runtime pipeline key.
          const auto fixed_activation_variant =
              static_cast<VulkanComputePipelineVariant>(
                  static_cast<std::uint32_t>(
                      VulkanComputePipelineVariant::FixedDirectActivationBegin) +
                  static_cast<std::uint32_t>(first->activation.input));
          candidate->recording->pipeline = first->runtime->acquire_compute_pipeline(
              vulkan_kernel_identity(
                  cooperative_q10
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q10
                  : cooperative_q8_split
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8Split
                  : cooperative_q8
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8
                  : llama_q8
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortLlamaQ8
                  : llama_q10
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortLlamaQ10
                  : scalar_tile
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8ScalarTile
                  : intdot_split && intdot_q8
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8IntDotSplit
                  : intdot_split && intdot_q10
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ10IntDotSplit
                  : intdot_q8
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8IntDot
                  : intdot_q10
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ10IntDot
                  : generic_split
                      ? encoded
                            ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortSplitFloat32
                            : VulkanKernelId::PagedKvCompiledDecodeCohortSplitFloat32
                  : tiled_prefill
                      ? prefill_kernel
                  : correctness
                      ? encoded
                            ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortCorrectnessFloat32
                            : VulkanKernelId::PagedKvCompiledDecodeCohortCorrectnessFloat32
                  : encoded
                      ? VulkanKernelId::PagedKvCompiledEncodedDecodeCohortFloat32
                      : VulkanKernelId::PagedKvCompiledDecodeCohortFloat32),
              fixed_activation_variant,
              cooperative_q10
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedNv2Q10Spv)
              : cooperative_q8_split
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedNv2Q8Split256Spv)
              : cooperative_q8
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedNv2Q8Long256Spv)
              : matrix_prefill
                  ? std::span<const std::uint32_t>(kPagedAttentionCompiledPrefillMatrixFp32Spv)
              : tiled_prefill
                  ? std::span<const std::uint32_t>(kPagedAttentionCompiledPrefillTiledFp32Spv)
              : correctness
                  ? encoded
                        ? std::span<const std::uint32_t>(
                              kPagedAttentionCompiledDecodeCohortFixedEncodedCorrectnessFp32Spv)
                        : std::span<const std::uint32_t>(
                              kPagedAttentionCompiledDecodeCohortFixedCorrectnessFp32Spv)
              : llama_q8
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedLlamaQ8Spv)
              : llama_q10
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedLlamaQ10Spv)
              : scalar_tile
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedQ8ScalarTileSpv)
              : intdot_split && intdot_q8
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedQ8IntDotSplitSpv)
              : intdot_split && intdot_q10
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedQ10IntDotSplitSpv)
              : intdot_q8 && generic_split
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedQ8IntDotGenericSplitSpv)
              : intdot_q8
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedQ8IntDotSpv)
              : intdot_q10 && generic_split
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedQ10IntDotGenericSplitSpv)
              : intdot_q10
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedQ10IntDotSpv)
              : generic_split
                  ? encoded
                        ? std::span<const std::uint32_t>(
                              kPagedAttentionCompiledDecodeCohortFixedEncodedSplitFp32Spv)
                        : std::span<const std::uint32_t>(
                              kPagedAttentionCompiledDecodeCohortFixedSplitFp32Spv)
              : specialized_q10
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedQ10Fp32Spv)
              : encoded && fixed_fp16
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedFp16Spv)
              : encoded && fixed_bf16
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedBf16Spv)
              : fixed_fp16
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedFp16Spv)
              : fixed_bf16
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedBf16Spv)
              : encoded
                  ? std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedEncodedFp32Spv)
                  : std::span<const std::uint32_t>(
                        kPagedAttentionCompiledDecodeCohortFixedFp32Spv),
              0, sizeof(candidate->recording->push),
              cooperative_q10 ? 3u : cooperative_q8_split ? 5u
              : cooperative_q8 ? 4u
              : llama_q8 ? 9u : llama_q10 ? 10u : scalar_tile ? 11u
                            : intdot_split && intdot_q8 ? 9u
                            : intdot_split && intdot_q10 ? 10u
                            : (intdot_q8 || intdot_q10) && generic_split ? 13u
                            : intdot_q8 ? 7u
                            : intdot_q10 ? 8u : generic_split ? 12u
                            : specialized_q10 ? 2u : 0u,
              specialization, fixed_count);
          if (generic_split || intdot_split || cooperative_q8_split)
            candidate->recording->split_reduce_pipeline =
                first->runtime->acquire_compute_pipeline(
                    vulkan_kernel_identity(
                        generic_split
                            ? VulkanKernelId::PagedKvCompiledDecodeCohortSplitReduce
                            : VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8SplitReduce),
                    VulkanComputePipelineVariant::FixedDirectActivationBegin,
                    generic_split
                        ? std::span<const std::uint32_t>(
                              kPagedAttentionCompiledDecodeFixedSplitReduceSpv)
                        : std::span<const std::uint32_t>(
                              kPagedAttentionFixedNv2Q8SplitReduceSpv),
                    0, sizeof(candidate->recording->push), generic_split ? 13u : 6u,
                    specialization,
                    fixed_count);
          if (writes_candidate)
            candidate->recording->write_pipeline = first->runtime->acquire_compute_pipeline(
                vulkan_kernel_identity(
                    encoded
                        ? VulkanKernelId::PagedKvCompiledEncodedDecodeCandidateWriteFloat32
                        : VulkanKernelId::PagedKvCompiledDecodeCandidateWriteFloat32),
                fixed_activation_variant,
                encoded && fixed_fp16
                    ? std::span<const std::uint32_t>(
                          kPagedAttentionCompiledDecodeWriteFixedEncodedFp16Spv)
                : encoded && fixed_bf16
                    ? std::span<const std::uint32_t>(
                          kPagedAttentionCompiledDecodeWriteFixedEncodedBf16Spv)
                : fixed_fp16
                    ? std::span<const std::uint32_t>(
                          kPagedAttentionCompiledDecodeWriteFixedFp16Spv)
                : fixed_bf16
                    ? std::span<const std::uint32_t>(
                          kPagedAttentionCompiledDecodeWriteFixedBf16Spv)
                : encoded
                    ? std::span<const std::uint32_t>(
                          kPagedAttentionCompiledDecodeWriteFixedEncodedFp32Spv)
                    : std::span<const std::uint32_t>(
                          kPagedAttentionCompiledDecodeWriteFixedFp32Spv),
                0,
                sizeof(candidate->recording->push), 0, specialization, fixed_count);
        }
        // Cache only selected kernel bodies. Invocation roots, visibility and
        // every timestamp stay on the executing primary, so another primary
        // may replay these same immutable bodies while this one is pending.
        const auto record_kernel = [&](const auto &pipeline, const auto &push,
                                       PreparedVulkanDispatch *dispatch) {
          auto lease = first->runtime->acquire_command_buffer(
              VulkanCommandBufferKind::Secondary);
          {
            auto access = lease.acquire_host_access();
            access.reset_command_buffer();
            const auto command = access.command_buffer();
            const vk::CommandBufferInheritanceInfo inheritance;
            command.begin(vk::CommandBufferBeginInfo(
                vk::CommandBufferUsageFlagBits::eSimultaneousUse, &inheritance));
            command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline());
            command.pushConstants(pipeline->pipeline_layout(),
                                  vk::ShaderStageFlagBits::eCompute, 0,
                                  sizeof(push), &push);
            if (dispatch)
              dispatch->encode_retained_secondary(command);
            else
              command.dispatch(base.query_head_count,
                               u32(members.size(), "split reduction members"), 1);
            command.end();
          }
          lease.retain_kernel_queries({}, 0, 0);
          candidate->recording->compiled_handles.push_back(lease.submission_handle());
          candidate->recording->compiled_commands.push_back(
              std::make_shared<VulkanCommandBufferLease>(std::move(lease)));
        };
        if (writes_candidate)
          record_kernel(candidate->recording->write_pipeline,
                        candidate->recording->writer_push,
                        &cohort->candidate_write_dispatch);
        record_kernel(candidate->recording->pipeline, candidate->recording->push,
                      &cohort->dispatch);
        if (candidate->recording->split_reduce_pipeline)
          record_kernel(candidate->recording->split_reduce_pipeline,
                        candidate->recording->push, nullptr);
        if (record_begin)
          record_execution_diagnostic_host_recording_interval(
              {ExecutionDiagnosticRecordingKind::AttentionSecondary,
               record_begin, execution_diagnostic_now_nanoseconds()});
        candidate->recording->recorded = true;
        if (fixed_compiled && compiled->cache_)
          compiled->cache_->remember_attention(candidate->recording);
        if (compiled_built)
          *compiled_built = true;
      } else {
        if (!candidate->recording->recorded || candidate->recording->compiled_commands.empty())
          return false;
        if (writes_candidate)
          cohort->candidate_write_dispatch.adopt_retained_encoding();
        cohort->dispatch.adopt_retained_encoding();
        if (compiled_reused)
          *compiled_reused = true;
      }
      compiled->impl_ = candidate;
      cohort->compiled = std::move(candidate);
    } else {
      {
        if (!fallback_arguments)
          return reject_compiled("fixed attention cohort argument frame is absent");
        validate_invocation_argument_bank(*fallback_arguments, first->runtime,
                                          kDecodeCohortDescriptorCount + 2);
        std::vector<vk::DeviceAddress> addresses(
            kDecodeCohortDescriptorCount, 0);
        for (std::size_t index = 0; index < addresses.size(); ++index) {
          const VulkanDeviceBuffer *buffer = nullptr;
          std::size_t offset = 0, extent = 0;
          if (index == 0) {
            buffer = &first->query_device->vulkan_buffer();
            offset = source_bytes(first->query_base_offset, "cohort query base");
            extent = source_bytes(checked_mul(total_rows,
                                              query_member_stride / rows,
                                              "cohort query extent"),
                                  "cohort query extent");
          } else if (index <= 64) {
            const bool key = index <= 32;
            const auto member_index = std::min(
                key ? index - 1 : index - 33, members.size() - 1);
            auto &value = *members[member_index]->impl_;
            buffer = key
                         ? &value.task_key_devices.front()->vulkan_buffer()
                         : &value.task_value_devices.front()->vulkan_buffer();
            const auto [key_elements, value_elements] =
                member_spans(*value.decode_block_push);
            offset = float32_bytes(key ? value.decode_block_push->key_offset
                               : value.decode_block_push->value_offset,
                           "cohort KV base");
            extent = float32_bytes(key ? key_elements : value_elements,
                           "cohort KV extent");
          } else if (index == 65) {
            buffer = &first->output_device->vulkan_buffer();
            offset = float32_bytes(first->output_base_offset, "cohort output base");
            extent = float32_bytes(checked_mul(total_rows,
                                       output_member_stride / rows,
                                       "cohort output extent"),
                           "cohort output extent");
          } else {
            buffer = &sink_buffer;
            offset = float32_bytes(base.sink_offset, "cohort sink base");
            extent = float32_bytes(first->sink_device
                               ? static_cast<std::size_t>(base.query_head_count)
                               : output_member_stride,
                           "cohort sink extent");
          }
          const VulkanBufferSlice operand{
              first->runtime->place(), *buffer, offset, extent};
          validate_vulkan_operand_slice(operand, first->runtime->place(), extent,
                                        sizeof(float), "invalid cohort operand");
          addresses[index] = buffer->device_address() + offset;
        }
        std::memcpy(fallback_arguments->buffer.persistent_mapped_data() +
                        fallback_arguments->offset_bytes,
                    addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
        // Visibility changes every step without changing the grouped shader
        // body. Publish it after the complete-pointer array in the same bank.
        const std::array current_parameters{
            cohort->push.token_count, cohort->push.first_page_token,
            std::bit_cast<std::uint32_t>(cohort->push.score_scale),
            std::bit_cast<std::uint32_t>(cohort->push.score_transform_parameter)};
        write_invocation_scalar_words(*fallback_arguments, addresses.size(),
                                      current_parameters);
        cohort->fixed_push = FixedDecodeCohortPushConstants{
            cohort->push,
            0,
            fallback_arguments->buffer.device_address() +
                fallback_arguments->offset_bytes};
        cohort->parameter_address = fallback_arguments->buffer.device_address() +
                                    fallback_arguments->offset_bytes;
        if (parameter_root) {
          cohort->parameter_root = *parameter_root;
          cohort->parameter_root->size_bytes = sizeof(vk::DeviceAddress);
          validate_invocation_argument_root(*cohort->parameter_root, first->runtime);
          cohort->fixed_push->arguments =
              parameter_root->buffer.device_address() + parameter_root->offset_bytes;
        }
        cohort->fixed_push->base.query_offset =
            cohort->fixed_push->base.key_offset =
                cohort->fixed_push->base.value_offset =
                    cohort->fixed_push->base.output_offset =
                        cohort->fixed_push->base.sink_offset = 0;
        cohort->fixed_push->base.token_count =
            cohort->fixed_push->base.first_page_token = 0;
        cohort->fixed_push->base.score_scale = 0.0f;
        cohort->fixed_push->base.score_transform_parameter = 0.0f;
        const std::array specialization{
            VulkanComputeSpecializationConstant(12, parameter_root ? 1u : 0u)};
        cohort->pipeline = first->runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(VulkanKernelId::PagedKvDecodeCohortFloat32),
            VulkanComputePipelineVariant::FixedDirectActivationBegin,
            kPagedAttentionDecodeCohortFixedFp32Spv, 0,
            sizeof(FixedDecodeCohortPushConstants), 0, specialization);
      }
    }
    for (std::size_t index = 0; index < members.size(); ++index) {
      auto &value = *members[index]->impl_;
      for (auto &dispatch : value.dispatches)
        dispatch.cancel_before_submission();
      value.dispatches.clear();
      value.decode_cohort = cohort;
      value.decode_cohort_index = index;
    }
    if (use_compiled)
      for (std::size_t index = 0; index < candidates.size(); ++index)
        candidates[index]->adopt_compiled_attention_write(
            encoded ? parameters : nullptr,
            member_strides ? status_word + index * record_words
                           : (parameter_row + index) * 4 + 3);
    // Only a successfully formed replacement is a fallback decision. Failed
    // construction/grouping probes must not create a false warning count.
    if (wants_split_reader && !q8_split_scratch)
      first->runtime->report_feature_fallback(
          "KV-axis split attention", "split scratch is unavailable",
          "retained unsplit attention");
    if ((forced_q8_matrix2 || forced_q10_matrix2) &&
        !cooperative_q8 && !cooperative_q10)
      first->runtime->report_feature_fallback(
          "experimental cooperative-matrix2 attention",
          !attention_capability.cooperative_matrix_nv2
              ? "device lacks cooperative-matrix2 capability"
              : "attention geometry is unsupported by the matrix2 reader",
          "retained ordinary attention");
    return true;
  } catch (const std::exception &error) {
    if (compiled)
      report_compiled_decode_unavailable(diagnostic_runtime, error.what());
    return false;
  } catch (...) {
    if (compiled)
      report_compiled_decode_unavailable(diagnostic_runtime,
                                         "unknown construction failure");
    return false;
  }
}

namespace {

std::size_t dense_summary_tile_count(std::size_t capacity_units,
                                     int tokens_per_unit, int tile_tokens) {
  const auto capacity_tokens = checked_mul(capacity_units, tokens_per_unit,
                                           "dense summary token capacity");
  return 1 + (capacity_tokens - 1) / tile_tokens;
}

// Dispatch tiles follow logical token coordinates from one retained K/V interval.
bool expand_dense_summary_grid(
    PreparedSingleGpuPagedAttention::Impl &p,
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::vector<PagedCachedAttentionTask> &tasks,
    std::size_t capacity_pages, const SingleGpuPagedAttentionLimits &limits,
    int first_visible_token) {
  constexpr int fused_summary_tile_tokens = 16;
  if (p.fused_summary && config.tile_tokens > fused_summary_tile_tokens)
    return false;
  const auto &layout = p.gpu_reservation->config();
  const auto required_end = p.gpu_authorization->candidate_end();
  const auto token_layout = layout.token_layout(p.layer);
  // Some encoded rows end at a halfword. Start both BDA roots at an aligned
  // allocation-unit boundary and express visibility by logical token index.
  const auto origin = first_visible_token / layout.tokens_per_page *
                      layout.tokens_per_page;
  const auto unit_count = static_cast<std::size_t>(1 +
      (required_end - 1) / layout.tokens_per_page - origin / layout.tokens_per_page);
  if (unit_count > limits.visible_pages)
    throw std::length_error("resident attention visible KV exceeds capacity");
  const auto visible_tokens = static_cast<std::size_t>(required_end - origin);
  const auto fits_index = [&](std::size_t row_stride) {
    return row_stride && visible_tokens <= UINT32_MAX / row_stride;
  };
  const auto owner = token_layout.prefix(1);
  const auto value_width = p.kv_b_device ? p.compact_rope_dim :
      static_cast<std::size_t>(p.compiled_rotary_dim.value_or(config.value_head_dim));
  if (!p.kv_b_device &&
      (!fits_index(std::max(owner.keys, static_cast<std::size_t>(config.kv_head_count) *
                                            config.key_head_dim)) ||
       !fits_index(std::max(owner.values, static_cast<std::size_t>(config.kv_head_count) *
                                              value_width))))
    return false;
  auto binding = p.gpu_reservation->bind_contiguous_tokens(p.layer, origin, required_end);
  if (!binding)
    return false;

  const auto tiles = dense_summary_tile_count(capacity_pages,
                                              layout.tokens_per_page,
                                              config.tile_tokens);
  const auto units = checked_mul(config.query_rows, config.query_head_count,
                                 "dense summary units");
  const auto count = checked_mul(units, tiles, "dense summary tiles");
  if (count > limits.tiles || count > limits.summaries)
    throw std::length_error("dense attention summary grid exceeds capacity");
  std::vector<PagedCachedAttentionTask> grid;
  grid.reserve(count);
  for (int row = 0; row < config.query_rows; ++row) {
    const int end = p.gpu_authorization->candidate_begin() + row + 1;
    const int begin = config.sliding_window ? std::max(0, end - config.sliding_window) : 0;
    for (int head = 0; head < config.query_head_count; ++head)
      for (std::size_t tile = 0; tile < tiles; ++tile) {
        const auto offset = std::min(tile * config.tile_tokens,
                                     static_cast<std::size_t>(end - begin));
        const auto start = begin + static_cast<int>(offset);
        grid.push_back({row, head, start, start + std::min(config.tile_tokens, end - start)});
      }
  }
  tasks = std::move(grid);
  p.summary_kv_planes = std::move(binding);
  p.summary_kv_token_begin = origin;
  p.summary_token_tiles = tiles;
  return true;
}

// Keep the admitted real-page inventory separate from the recorded capacity.
// Padding adds only empty summary slots; it never invents a physical KV owner.
void expand_current_summary_grid(
    PreparedSingleGpuPagedAttention::Impl &p,
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::vector<PagedCachedAttentionTask> &tasks,
    const SingleGpuPagedAttentionLimits &limits) {
  if (!p.fixed_buffers || !p.invocation_arguments || p.explicit_noncausal_tiles)
    return;
  const auto page_tokens = p.gpu_reservation->config().tokens_per_page;
  const auto first_page = tasks.front().logical_begin / page_tokens;
  const auto last_page = (tasks.back().logical_end - 1) / page_tokens;
  const auto capacity = p.gpu_reservation->attention_recording_capacity_pages(
      static_cast<std::size_t>(last_page - first_page + 1));
  if (expand_dense_summary_grid(p, config, tasks, capacity, limits,
                                tasks.front().logical_begin)) {
    // The new grid indexes the plane roots directly. It has different tile
    // indices and lifetimes from the explicit list that it replaced.
    p.resident_kv_planes.reset();
    p.task_kv_tiles.clear();
    p.task_key_devices.clear();
    p.task_value_devices.clear();
    p.task_key_offsets.clear();
    p.task_value_offsets.clear();
    return;
  }
  const auto tiles = (static_cast<std::size_t>(page_tokens) + config.tile_tokens - 1) /
                     config.tile_tokens;
  const auto per_head = checked_mul(capacity, tiles, "summary grid per head");
  const auto count = checked_mul(checked_mul(config.query_rows, config.query_head_count,
      "summary grid units"), per_head, "summary grid tasks");
  if (count > limits.tiles || count > limits.summaries)
    throw std::length_error("resident summary grid exceeds task capacity");
  std::vector<PagedCachedAttentionTask> grid(count);
  const auto absent = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> sources(count, absent);
  for (std::size_t i = 0; i < count; ++i) {
    const auto unit = i / per_head;
    grid[i] = {static_cast<int>(unit / config.query_head_count),
               static_cast<int>(unit % config.query_head_count),
               tasks.front().logical_begin, tasks.front().logical_begin};
  }
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    const auto &task = tasks[i];
    const auto page = task.logical_begin / page_tokens;
    const auto end = p.gpu_authorization->candidate_begin() + task.query_row + 1;
    const auto begin = config.sliding_window ? std::max(0, end - config.sliding_window) : 0;
    const auto tile = static_cast<std::size_t>(
        (task.logical_begin - std::max(begin, page * page_tokens)) / config.tile_tokens);
    const auto index = (static_cast<std::size_t>(task.query_row) * config.query_head_count +
                       task.query_head) * per_head +
                       static_cast<std::size_t>(page - first_page) * tiles + tile;
    if (index >= count || sources[index] != absent)
      throw std::logic_error("summary task is outside its unique grid slot");
    grid[index] = task;
    sources[index] = i;
  }
  const auto expand = [&](auto &values) {
    std::decay_t<decltype(values)> expanded(count);
    for (std::size_t i = 0; i < count; ++i)
      if (sources[i] != absent)
        expanded[i] = std::move(values[sources[i]]);
    values = std::move(expanded);
  };
  expand(p.task_kv_tiles);
  expand(p.task_key_devices);
  expand(p.task_value_devices);
  expand(p.task_key_offsets);
  expand(p.task_value_offsets);
  tasks = std::move(grid);
  p.summary_capacity_pages = capacity;
}

// Logical tasks are ordered by row, then head, then token. Each row covers
// one continuous window which is identical for all heads. Map only the two
// window endpoints to the validated reservation and count the interval union.
std::size_t visible_resident_pages(std::span<const PagedCachedAttentionTask> tasks,
                                   int token_capacity, int page_width,
                                   int resident_end) {
  using Range = std::pair<std::size_t, std::size_t>;
  std::vector<Range> ranges;
  while (!tasks.empty()) {
    const auto next = std::upper_bound(
        tasks.begin(), tasks.end(), tasks.front().query_row,
        [](int row, const auto &task) { return row < task.query_row; });
    const auto begin = tasks.front().logical_begin;
    const auto end = std::min(resident_end, std::prev(next)->logical_end);
    tasks = tasks.subspan(static_cast<std::size_t>(next - tasks.begin()));
    if (begin >= end)
      continue;
    if (begin < 0 || end > token_capacity)
      throw std::invalid_argument("resident attention window exceeds its owner capacity");
    Range window{static_cast<std::size_t>(begin / page_width),
                 static_cast<std::size_t>((end - 1) / page_width) + 1};
    if (!ranges.empty() && window.first <= ranges.back().second &&
        window.second >= ranges.back().first) {
      auto &tail = ranges.back();
      tail = {std::min(tail.first, window.first), std::max(tail.second, window.second)};
    } else {
      ranges.push_back(window);
    }
  }
  // Ordinary contiguous positions produce a single range. Explicit sparse
  // positions may revisit an earlier window in any order.
  std::sort(ranges.begin(), ranges.end());
  std::size_t count = 0, covered_end = 0;
  for (const auto &[begin, end] : ranges) {
    if (end > covered_end) {
      count += end - std::max(begin, covered_end);
      covered_end = end;
    }
  }
  return count;
}

// Derives the same page-aware task and reduction envelope for every resident
// summary representation with BDA operands.
SingleGpuPagedAttentionLimits plan_resident_attention_limits(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> positions,
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    const std::shared_ptr<VulkanRuntime> &runtime, bool batch_heads,
    bool compiler_owned_dispatch = false,
    const ResidentPagedAttentionTaskPlan *task_plan = nullptr,
    std::span<const int> image_block_ends = {}, bool dense_token_tiles = false,
    bool exact_tiles = false) {
  if (!runtime || !reservation || config.query_rows <= 0 ||
      config.query_head_count <= 0 || config.kv_head_count <= 0 ||
      config.value_head_dim <= 0 || config.tile_tokens <= 0 ||
      positions.size() != static_cast<std::size_t>(config.query_rows))
    throw std::invalid_argument("resident attention planning is incomplete");
  const int page_width = reservation->config().tokens_per_page;
  const int token_capacity = reservation->request_token_capacity(
      reservation->config().request);
  std::size_t visible_pages = 0;
  std::size_t canonical_tasks = 0;
  std::optional<ResidentPagedAttentionTaskPlan> local_plan;
  std::span<const PagedCachedAttentionTask> tasks;
  const bool fixed_grid = reservation->uses_fixed_buffers() &&
                          !config.bidirectional_canvas && !exact_tiles;
  const bool valid_causal_visibility =
      (config.visibility == PagedCachedAttentionVisibility::FullCausal &&
       config.sliding_window == 0) ||
      (config.visibility == PagedCachedAttentionVisibility::SlidingCausal &&
       config.sliding_window > 0);
  // A continuous causal interval determines fixed-frame capacity directly.
  // Page-split tasks are needed only for the explicit and compiled paths.
  bool continuous = fixed_grid && !compiler_owned_dispatch &&
      image_block_ends.empty() && valid_causal_visibility &&
      positions.front() >= 0 &&
      positions.back() < std::numeric_limits<int>::max();
  for (std::size_t row = 1; continuous && row < positions.size(); ++row)
    continuous = positions[row] == static_cast<std::int64_t>(positions.front()) +
                                      static_cast<std::int64_t>(row);
  if (continuous) {
    const auto begin = config.sliding_window
        ? std::max(0, positions.front() + 1 - config.sliding_window) : 0;
    if (begin > positions.back() || positions.back() >= token_capacity)
      throw std::invalid_argument("resident attention window has no storage range");
    visible_pages = static_cast<std::size_t>(
        positions.back() / page_width - begin / page_width + 1);
  } else {
    if (!task_plan) {
      local_plan.emplace(config, positions, dense_token_tiles ? 0 : page_width,
                         compiler_owned_dispatch, image_block_ends);
      task_plan = &*local_plan;
    }
    tasks = task_plan->tasks();
    if (tasks.empty())
      throw std::invalid_argument("resident attention has no visible tasks");
    canonical_tasks = task_plan->canonical_task_count();
    visible_pages = visible_resident_pages(
        tasks, token_capacity, page_width,
        config.bidirectional_canvas ? positions.front()
                                    : std::numeric_limits<int>::max());
  }
  const auto rows = static_cast<std::size_t>(config.query_rows);
  const auto heads = static_cast<std::size_t>(config.query_head_count);
  const auto reductions = checked_mul(rows, heads, "resident reductions");
  SingleGpuPagedAttentionLimits limits;
  limits.in_flight_operations = 1;
  limits.query_rows = rows;
  limits.query_heads = heads;
  limits.kv_heads = static_cast<std::size_t>(config.kv_head_count);
  limits.visible_pages = visible_pages;
  limits.tiles = canonical_tasks;
  limits.device_memory = SingleGpuPagedAttentionDeviceMemory::DeviceLocal;
  // This arm borrows pages and tensor ranges only. The retained cohort owns
  // descriptors/secondary commands and the evaluation owns its covering fence;
  // neither planning nor construction reserves a throwaway summary allocation.
  if (compiler_owned_dispatch)
    return limits;
  // Fixed reader admission covers capacity; only real currently visible pages
  // above participate in binding validation. Reserving identity tiles must
  // neither materialize future KV pages nor require metadata for absent pages.
  const auto summary = [&]() -> ResidentAttentionSummaryLayout {
    if (!fixed_grid)
      return {canonical_tasks, ResidentAttentionSummaryLayout::workspace_for_tasks(
                                   tasks, config.value_head_dim)};
    const auto capacity = reservation->attention_recording_capacity_pages(visible_pages);
    return dense_token_tiles
        ? resident_attention_summary_layout(
              config, dense_summary_tile_count(capacity, page_width, config.tile_tokens))
        : paged_cached_attention_summary_grid(config, capacity, page_width);
  }();
  limits.tiles = summary.tasks;
  const auto dispatch_count = gpu_resident_paged_attention_dispatch_count(
      summary.tasks, rows, heads, batch_heads);
  limits.summaries = summary.tasks;
  limits.reductions = reductions;
  limits.descriptor_sets = 0;
  limits.descriptors = 0;
  limits.command_buffers = 1;
  limits.fences = 1;
  limits.timestamp_query_pairs =
      runtime->timing_mode() == VulkanTimingMode::EnabledIfSupported &&
              runtime->capability_snapshot().timestamp_availability ==
                  VulkanTimestampAvailability::Supported
          ? dispatch_count
          : 0;
  const auto allocation_bytes =
      resident_summary_allocation_bytes(runtime, reservation, summary.workspace_bytes);
  limits.retained_device_bytes = allocation_bytes;
  limits.workspace_bytes = allocation_bytes;
  limits.device_memory = SingleGpuPagedAttentionDeviceMemory::DeviceLocal;
  return limits;
}

} // namespace

bool supports_fused_gpu_resident_attention(
    const VulkanComputeCapabilitySnapshot &capability,
    std::size_t tokens_per_page) noexcept {
  constexpr std::uint32_t workgroup_size = 128;
  // The largest fused/decode variant retains 256 QK partials, sixteen scores,
  // sixteen weights, and six online-softmax scalars in shared memory.
  constexpr std::uint32_t shared_bytes = 294 * sizeof(float);
  return capability.api_version >= VK_API_VERSION_1_1 &&
         capability.max_workgroup_invocations >= workgroup_size &&
         capability.max_workgroup_size_x >= workgroup_size &&
         capability.max_compute_shared_memory_size >= shared_bytes &&
         tokens_per_page > 0 && tokens_per_page <= 16;
}

bool supports_tiled_prefill_attention(
    const VulkanComputeCapabilitySnapshot &capability,
    std::size_t rows, std::size_t heads, std::size_t key_dimension,
    std::size_t value_dimension) noexcept {
  return rows > kLegacyCompiledPrefillRows &&
         key_dimension == kTiledPrefillHeadSize &&
         value_dimension == kTiledPrefillHeadSize &&
         heads <= capability.max_workgroup_count_x &&
         tiled_prefill_row_groups(rows) <= capability.max_workgroup_count_z &&
         capability.subgroup_shuffle &&
         capability.subgroup_size >= kTiledPrefillLanesPerScore &&
         capability.subgroup_size % kTiledPrefillLanesPerScore == 0 &&
         capability.max_workgroup_invocations >= kTiledPrefillWorkgroupSize &&
         capability.max_workgroup_size_x >= kTiledPrefillWorkgroupSize &&
         capability.max_compute_shared_memory_size >= kTiledPrefillSharedBytes;
}

bool supports_matrix_prefill_attention(
    const VulkanComputeCapabilitySnapshot &capability,
    std::size_t rows) noexcept {
  // Bound the compiler's shared working set of the measured 64x32 kernel.
  constexpr std::size_t shared_bytes = 24 * 1024;
  return rows >= kPrefillAttentionMatrixRows &&
         capability.cooperative_matrix_prefill_64x32 &&
         capability.max_compute_shared_memory_size >= shared_bytes &&
         capability.max_workgroup_invocations >= kPrefillAttentionMatrixLanes &&
         capability.max_workgroup_size_x >= kPrefillAttentionMatrixLanes;
}

std::size_t compiled_causal_attention_interval_capacity(
    const VulkanKvRequestReservation &reservation, int semantic_layer,
    int required_token_end, const VulkanRuntime &runtime) {
  if (required_token_end <= 0) return 0;
  const auto prefix = reservation.strided_owner_prefix(semantic_layer);
  if (!prefix || required_token_end > prefix->published_tokens ||
      prefix->origin->block->first_page != 0)
    return 0;
  const auto &origin = prefix->origin;
  const auto &block = *origin->block;
  const auto page_tokens = static_cast<std::size_t>(reservation.config().tokens_per_page);
  const auto required_pages =
      (static_cast<std::size_t>(required_token_end) - 1) / page_tokens + 1;
  const auto fixed = reservation.uses_fixed_buffers();
  const auto retained_pages = std::min({prefix->references,
      addressable_kv_pages(block.keys.size(), origin->key_offset_bytes,
                           prefix->key_stride, origin->key_size_bytes),
      addressable_kv_pages(block.values.size(), origin->value_offset_bytes,
                           prefix->value_stride, origin->value_size_bytes)});
  if (retained_pages < required_pages)
    return 0;
  const auto extent = [&](const VulkanDeviceBuffer &buffer,
                          std::size_t offset, std::size_t stride,
                          std::size_t first_page_bytes) {
    const auto buffer_bytes = static_cast<std::size_t>(buffer.size());
    if (offset >= buffer_bytes)
      return std::size_t{0};
    if (!fixed)
      return buffer_bytes - offset;
    const auto preceding = checked::try_multiply(retained_pages - 1, stride);
    const auto result = preceding
                            ? checked::try_add(preceding.value(),
                                               first_page_bytes)
                            : checked::Result<std::size_t>::failure();
    return result ? result.value() : std::size_t{0};
  };
  if (!fixed && (origin->key_offset_bytes || origin->value_offset_bytes))
    return 0;
  const auto key_begin = fixed ? origin->key_offset_bytes : 0;
  const auto value_begin = fixed ? origin->value_offset_bytes : 0;
  const auto key_range =
      extent(block.keys, key_begin, prefix->key_stride,
             origin->key_size_bytes);
  const auto value_range =
      extent(block.values, value_begin, prefix->value_stride,
             origin->value_size_bytes);
  if (!key_range || !value_range)
    return 0;
  const auto capacity = checked::try_multiply(retained_pages, page_tokens);
  if (!capacity || capacity.value() <
                       static_cast<std::size_t>(required_token_end) ||
      capacity.value() > std::numeric_limits<std::uint32_t>::max())
    return 0;
  try {
    (void)descriptor(block.keys, key_begin, key_range, runtime);
    (void)descriptor(block.values, value_begin, value_range, runtime);
  } catch (const std::invalid_argument &) {
    return 0;
  } catch (const std::length_error &) {
    return 0;
  }
  return capacity.value();
}

bool can_bind_compiled_causal_attention_interval(
    const VulkanKvRequestReservation &reservation, int semantic_layer,
    int required_token_end, const VulkanRuntime &runtime) {
  return compiled_causal_attention_interval_capacity(
             reservation, semantic_layer, required_token_end, runtime) != 0;
}

namespace {

// Selects the fused arithmetic only from an existing computation-mode choice
// and exact device/page facts. A model or family name never participates, and
// unsupported Performance execution rejects before any command is admitted.
bool fused_resident_attention_supported(
    const SingleGpuResidentPagedAttentionSpec &spec,
    const std::shared_ptr<VulkanRuntime> &runtime) noexcept {
  if (spec.computation_mode != ComputationMode::Performance || !runtime ||
      !spec.reservation)
    return false;
  const auto &request = spec.reservation->config();
  return supports_fused_gpu_resident_attention(runtime->capability_snapshot(),
                                               request.tokens_per_page);
}

// Public planning and construction resolve the same physical representation.
// Logical attention values are latent, while the retained value page stores
// only the source's shared rotary key. No model identity selects this algebra.
void validate_resident_latent_layout(
    const SingleGpuResidentPagedAttentionSpec &spec,
    const std::shared_ptr<VulkanRuntime> &runtime) {
  if (!spec.latent_layout)
    return;
  if (!runtime || !spec.reservation ||
      spec.config.query_rows <= 0 || spec.config.kv_head_count != 1 ||
      spec.config.key_head_dim <= 0 ||
      spec.config.value_head_dim != spec.config.key_head_dim ||
      spec.latent_layout->rotary_width <= 0 ||
      !supports_fused_gpu_resident_attention(
          runtime->capability_snapshot(),
          spec.reservation->config().tokens_per_page))
    throw std::invalid_argument(
        "resident latent attention layout is ineligible");
  const auto &rotary = spec.latent_layout->rotary_queries;
  if (!rotary.is_valid() ||
      rotary.desc() !=
          TensorDesc(spec.queries.desc().dtype,
                     {spec.config.query_rows, spec.config.query_head_count,
                      spec.latent_layout->rotary_width}) ||
      !rotary.storage()->is_vulkan_storage() ||
      rotary.storage()->vulkan_buffer().runtime() != runtime ||
      rotary.offset_bytes() % tensor_dtype_size(rotary.desc().dtype) != 0 ||
      !(rotary.storage()->vulkan_buffer().usage() &
        vk::BufferUsageFlagBits::eStorageBuffer))
    throw std::invalid_argument("compiled latent rotary query is invalid");
}

} // namespace

// A rectangular summary grid has one cell per head, but the resident reader
// normally dispatches all heads together. Keep this distinction shared by
// operation planning and the backend's initialization-time query reservation.
std::size_t gpu_resident_paged_attention_dispatch_count(
    std::size_t summary_slots, std::size_t query_rows,
    std::size_t query_heads, bool batch_heads) {
  if (!query_heads || (batch_heads && summary_slots % query_heads != 0))
    throw std::invalid_argument("resident attention head grid is invalid");
  const auto summaries = batch_heads ? summary_slots / query_heads : summary_slots;
  const auto reductions = batch_heads
      ? query_rows : checked_mul(query_rows, query_heads, "resident reductions");
  return checked_add(summaries, reductions, "resident dispatches");
}

namespace {
void validate_resident_image_visibility(
    const SingleGpuResidentPagedAttentionSpec &spec) {
  if (spec.image_block_ends.empty())
    return;
  if (spec.defer_decode_cohort_dispatch || spec.latent_layout ||
      spec.cache_positions.empty())
    throw std::invalid_argument("image attention needs explicit per-row tiles");
  const auto candidate_begin = spec.authorization.candidate_begin();
  const auto candidate_end = spec.authorization.candidate_end();
  const auto query_begin = spec.cache_positions.front();
  const auto query_end =
      static_cast<std::int64_t>(query_begin) +
      static_cast<std::int64_t>(spec.cache_positions.size());
  if (query_begin < candidate_begin || query_end > candidate_end ||
      std::any_of(spec.image_block_ends.begin(), spec.image_block_ends.end(),
                  [&](int end) { return end > candidate_end; }))
    throw std::invalid_argument("image attention exceeds authorized candidate KV");
  // The resident reader can bind a planned candidate now. Submit still
  // requires either its publication or an exact same-queue predecessor.
}
} // namespace

SingleGpuPagedAttentionLimits plan_gpu_resident_paged_attention_limits(
    const SingleGpuResidentPagedAttentionSpec &spec,
    const std::shared_ptr<VulkanRuntime> &runtime) {
  if (spec.reservation && spec.reservation->config().block_format &&
      spec.latent_layout && !spec.reservation->config().encoded_key_only)
    throw std::invalid_argument(
        "encoded GPU KV fixed/compiled/latent attention is not yet available");
  validate_resident_latent_layout(spec, runtime);
  if (!spec.selected_attention && spec.computation_mode == ComputationMode::Performance &&
      !fused_resident_attention_supported(spec, runtime))
    throw std::invalid_argument(
        "fused resident attention is unsupported by this device or page");

  // Deferred construction keeps summary and private command/fence demand zero.
  // An ordinary reader may use its canonical individual shader in a cold
  // evaluation primary, including absorbed latent pages and typed queries.
  if (spec.defer_decode_cohort_dispatch &&
      (!spec.evaluation_owned_fence || spec.config.query_rows <= 0))
    throw std::invalid_argument(
        "deferred decode cohort attention is ineligible");
  validate_resident_image_visibility(spec);
  auto limits = plan_resident_attention_limits(
      spec.config, spec.cache_positions, spec.reservation, runtime, true,
      spec.defer_decode_cohort_dispatch,
      spec.reservation && spec.task_plan && spec.task_plan->matches(
                            spec.config, spec.cache_positions,
                            spec.reservation->config().tokens_per_page,
                            spec.defer_decode_cohort_dispatch, spec.image_block_ends)
          ? spec.task_plan.get()
          : nullptr,
      spec.image_block_ends);
  if (spec.defer_decode_cohort_dispatch && spec.config.query_rows == 1 &&
      !spec.latent_layout &&
      spec.queries.desc().dtype == TensorDType::Float32) {
    limits.descriptor_sets = 0;
    limits.descriptors = 0;
    limits.timestamp_query_pairs =
        runtime->timing_mode() == VulkanTimingMode::EnabledIfSupported &&
                runtime->capability_snapshot().timestamp_availability ==
                    VulkanTimestampAvailability::Supported
            ? 1
            : 0;
  }
  return limits;
}

SingleGpuPagedAttentionLimits plan_gpu_resident_compact_mla_attention_limits(
    const SingleGpuResidentCompactMlaAttentionSpec &spec,
    const std::shared_ptr<VulkanRuntime> &runtime) {
  if (spec.nonrotary_query_width <= 0 || spec.rotary_width <= 0 ||
      spec.task_config.kv_head_count != 1 ||
      (spec.reservation && spec.reservation->config().block_format &&
       !spec.reservation->config().encoded_key_only) ||
      spec.task_config.score_transform != AttentionScoreTransform::None)
    throw std::invalid_argument("compact MLA planning geometry is invalid");
  if (!spec.reservation ||
      !spec.reservation->has_contiguous_token_prefix(spec.authorization.layer(),
                                                     spec.authorization.candidate_end()))
    throw std::invalid_argument("compact MLA requires contiguous latent and rotary planes");
  return plan_resident_attention_limits(
      spec.task_config, spec.cache_positions, spec.reservation, runtime, false,
      false, nullptr, {}, true);
}

PreparedSingleGpuPagedAttention prepare_single_gpu_paged_attention(
    PreparedCpuFloat32PagedCachedAttention prepared,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuPagedAttentionLimits &limits,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> route) {
  if (!runtime || !route || identity.operation == 0 ||
      identity.request_epoch == 0 || identity.transaction == 0)
    throw std::invalid_argument("invalid paged attention execution identity");
  auto impl = std::make_unique<PreparedSingleGpuPagedAttention::Impl>(
      std::move(prepared));
  impl->view = PagedCachedAttentionAuthorityAccess::view(*impl->cpu_authority);
  if (identity.transaction != impl->view.transaction)
    throw std::invalid_argument(
        "paged attention transaction identity does not match authority");
  impl->runtime = runtime;
  impl->identity = identity;
  impl->route = std::move(route);
  impl->request = impl->view.request;
  impl->transaction = impl->view.transaction;
  impl->layer = impl->view.layer;
  const auto &config = *impl->view.config;
  const auto rows = static_cast<std::size_t>(config.query_rows);
  impl->query_rows = rows;
  const auto heads = static_cast<std::size_t>(config.query_head_count);
  const auto key_dim = static_cast<std::size_t>(config.key_head_dim);
  const auto value_dim = static_cast<std::size_t>(config.value_head_dim);
  const auto kv_heads = static_cast<std::size_t>(config.kv_head_count);
  const auto summaries = impl->view.tasks.size();
  const auto reductions = checked_mul(rows, heads, "reduction count");
  if (limits.in_flight_operations < 1 || rows > limits.query_rows ||
      heads > limits.query_heads || kv_heads > limits.kv_heads ||
      summaries > limits.tiles || summaries > limits.summaries ||
      reductions > limits.reductions)
    throw std::length_error("paged attention count capacity exceeded");
  if (summaries == 0 ||
      summaries > checked_mul(reductions, std::size_t{256}, "task bound") ||
      config.tile_tokens > 256)
    throw std::invalid_argument("paged attention task geometry is unsupported");
  int logical_begin = impl->view.tasks.front().logical_begin;
  for (const auto &task : impl->view.tasks)
    logical_begin = std::min(logical_begin, task.logical_begin);
  if (logical_begin < 0 || impl->view.candidate_end <= logical_begin)
    throw std::invalid_argument("paged attention visible range is invalid");
  impl->logical_begin = static_cast<std::size_t>(logical_begin);
  const auto visible_tokens =
      static_cast<std::size_t>(impl->view.candidate_end - logical_begin);
  const auto query_elements =
      checked_mul(checked_mul(rows, heads, "query"), key_dim, "query");
  const auto key_elements =
      checked_mul(checked_mul(visible_tokens, kv_heads, "visible keys"),
                  key_dim, "visible keys");
  const auto value_elements =
      checked_mul(checked_mul(visible_tokens, kv_heads, "visible values"),
                  value_dim, "visible values");
  const auto summary_stride = checked_add(2, value_dim, "summary stride");
  const auto summary_elements =
      checked_mul(summaries, summary_stride, "summary elements");
  const auto output_elements =
      checked_mul(checked_mul(rows, heads, "output"), value_dim, "output");
  const auto sink_elements =
      impl->view.attention_sinks->has_value() ? heads : 0;
  const auto query_bytes = float32_bytes(query_elements, "query bytes");
  const auto key_bytes = float32_bytes(key_elements, "key bytes");
  const auto value_bytes = float32_bytes(value_elements, "value bytes");
  const auto summary_bytes = float32_bytes(summary_elements, "summary bytes");
  const auto output_bytes = float32_bytes(output_elements, "output bytes");
  const auto sink_bytes = float32_bytes(sink_elements, "sink bytes");
  std::size_t clipped_page_bytes = 0;
  std::vector<std::pair<int, int>> committed_intervals;
  committed_intervals.reserve(impl->view.host_ranges.size());
  for (const auto &page : impl->view.host_ranges) {
    const auto page_end =
        checked::try_add(page.logical_token_begin, page.token_count);
    if (page.logical_token_begin < 0 || page.token_count <= 0 || !page.keys ||
        !page.values || !page_end)
      throw std::invalid_argument("paged attention page authority is invalid");
    const int begin = std::max(page.logical_token_begin, logical_begin);
    const int end = std::min(page_end.value(), impl->view.candidate_begin);
    if (begin < end) {
      const auto count = static_cast<std::size_t>(end - begin);
      const auto key_row_elements =
          checked_mul(kv_heads, key_dim, "clipped key row");
      const auto value_row_elements =
          checked_mul(kv_heads, value_dim, "clipped value row");
      clipped_page_bytes =
          checked_add(clipped_page_bytes,
                      checked_add(float32_bytes(checked_mul(count, key_row_elements,
                                                    "clipped key elements"),
                                        "clipped key bytes"),
                                  float32_bytes(checked_mul(count, value_row_elements,
                                                    "clipped value elements"),
                                        "clipped value bytes"),
                                  "clipped page bytes"),
                      "clipped page bytes");
      committed_intervals.emplace_back(begin, end);
    }
  }
  std::sort(committed_intervals.begin(), committed_intervals.end());
  if (committed_intervals.size() > limits.visible_pages)
    throw std::length_error("paged attention visible-page capacity exceeded");
  int covered = logical_begin;
  for (const auto [begin, end] : committed_intervals) {
    if (begin != covered)
      throw std::invalid_argument(
          "paged attention committed page coverage is not exact");
    covered = end;
  }
  if (covered != impl->view.candidate_begin)
    throw std::invalid_argument(
        "paged attention committed page coverage is incomplete");
  if (clipped_page_bytes > limits.clipped_page_bytes)
    throw std::length_error("paged attention clipped-page capacity exceeded");
  const auto retained_device = checked_add(
      checked_add(checked_add(query_bytes, key_bytes, "device bytes"),
                  value_bytes, "device bytes"),
      checked_add(summary_bytes,
                  checked_add(output_bytes, sink_bytes, "device bytes"),
                  "device bytes"),
      "device bytes");
  if (retained_device > limits.retained_device_bytes ||
      summary_bytes > limits.workspace_bytes)
    throw std::length_error("paged attention byte capacity exceeded");
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferDst |
                     vk::BufferUsageFlagBits::eTransferSrc;
  const bool device_local =
      limits.device_memory == SingleGpuPagedAttentionDeviceMemory::DeviceLocal;
  const auto properties =
      device_local
          ? vk::MemoryPropertyFlags(vk::MemoryPropertyFlagBits::eDeviceLocal)
          : vk::MemoryPropertyFlags(vk::MemoryPropertyFlagBits::eHostVisible |
                                    vk::MemoryPropertyFlagBits::eHostCoherent);
  const auto tensor_memory = device_local ? TensorMemoryKind::GpuDeviceLocal
                                          : TensorMemoryKind::GpuHostVisible;
  const auto physical_memory = device_local
                                   ? PhysicalMemoryKind::DeviceLocal
                                   : PhysicalMemoryKind::DeviceHostVisible;
  const auto make_device = [&](std::size_t size) {
    return TensorStorage::make_vulkan(
        runtime->place(), tensor_memory,
        runtime->create_buffer(size, usage, properties));
  };
  impl->query_device = make_device(query_bytes);
  impl->key_device = make_device(key_bytes);
  impl->value_device = make_device(value_bytes);
  impl->summary_device = make_device(summary_bytes);
  impl->output_device = make_device(output_bytes);
  if (sink_bytes)
    impl->sink_device = make_device(sink_bytes);

  std::uint64_t transfer_id = identity.operation;
  const auto add_h2d = [&](const std::shared_ptr<TensorStorage> &source,
                           std::size_t source_offset,
                           const std::shared_ptr<TensorStorage> &destination,
                           std::size_t destination_offset, std::size_t size) {
    const auto next_transfer_id =
        checked::try_add(transfer_id, std::uint64_t{1});
    if (!next_transfer_id)
      throw std::invalid_argument("paged attention transfer identity overflow");
    transfer_id = next_transfer_id.value();
    impl->input_transfers.push_back(
        make_transfer(source, source_offset, destination, destination_offset,
                      size, h2d(runtime->place(), physical_memory), transfer_id,
                      identity.operation));
  };
  impl->input_transfers.reserve(3 + impl->view.host_ranges.size() * 2 +
                                (sink_bytes ? 1 : 0));
  const auto &query = impl->view.queries->tensor();
  const auto &new_keys = impl->view.new_keys->tensor();
  const auto &new_values = impl->view.new_values->tensor();
  if (!query.storage()->is_host_storage() ||
      !new_keys.storage()->is_host_storage() ||
      !new_values.storage()->is_host_storage())
    throw std::invalid_argument(
        "paged attention transfer source is not authoritative host storage");
  add_h2d(query.storage(), query.offset_bytes(), impl->query_device, 0,
          query_bytes);
  const auto key_row = checked_mul(kv_heads, key_dim, "key row");
  const auto value_row = checked_mul(kv_heads, value_dim, "value row");
  for (const auto &page : impl->view.host_ranges) {
    const auto begin = std::max(page.logical_token_begin, logical_begin);
    const auto end = std::min(page.logical_token_begin + page.token_count,
                              impl->view.candidate_begin);
    if (begin >= end)
      continue;
    const auto count = static_cast<std::size_t>(end - begin);
    const auto page_offset =
        static_cast<std::size_t>(begin - page.logical_token_begin);
    const auto logical_offset = static_cast<std::size_t>(begin - logical_begin);
    auto key_source = TensorStorage::make_host_read_only_external_view(
        Place::local_cpu(), TensorMemoryKind::HostPageable,
        impl->view.host_range_owner, reinterpret_cast<const std::byte *>(page.keys),
        float32_bytes(static_cast<std::size_t>(page.token_count) * key_row,
              "page key bytes"));
    auto value_source = TensorStorage::make_host_read_only_external_view(
        Place::local_cpu(), TensorMemoryKind::HostPageable,
        impl->view.host_range_owner, reinterpret_cast<const std::byte *>(page.values),
        float32_bytes(static_cast<std::size_t>(page.token_count) * value_row,
              "page value bytes"));
    add_h2d(key_source, float32_bytes(page_offset * key_row, "page key offset"),
            impl->key_device,
            float32_bytes(logical_offset * key_row, "logical key offset"),
            float32_bytes(count * key_row, "clipped key bytes"));
    add_h2d(value_source, float32_bytes(page_offset * value_row, "page value offset"),
            impl->value_device,
            float32_bytes(logical_offset * value_row, "logical value offset"),
            float32_bytes(count * value_row, "clipped value bytes"));
  }
  const auto candidate_offset =
      static_cast<std::size_t>(impl->view.candidate_begin - logical_begin);
  add_h2d(new_keys.storage(), new_keys.offset_bytes(), impl->key_device,
          float32_bytes(candidate_offset * key_row, "candidate key offset"),
          new_keys.desc().byte_size);
  add_h2d(new_values.storage(), new_values.offset_bytes(), impl->value_device,
          float32_bytes(candidate_offset * value_row, "candidate value offset"),
          new_values.desc().byte_size);
  if (sink_bytes) {
    const auto &sink = impl->view.attention_sinks->value().tensor();
    if (!sink.storage()->is_host_storage())
      throw std::invalid_argument("paged attention sink is not host storage");
    add_h2d(sink.storage(), sink.offset_bytes(), impl->sink_device, 0,
            sink_bytes);
  }
  const auto host_input_bytes = checked_add(
      checked_add(query_bytes, new_keys.desc().byte_size, "host bytes"),
      checked_add(new_values.desc().byte_size, sink_bytes, "host bytes"),
      "host bytes");
  const auto &host_workspace = *impl->view.workspace;
  std::size_t retained_workspace_bytes = checked_add(
      checked_add(host_workspace.weighted_values.tensor().desc().byte_size,
                  host_workspace.maxima.tensor().desc().byte_size,
                  "retained workspace bytes"),
      host_workspace.denominators.tensor().desc().byte_size,
      "retained workspace bytes");
  if (host_workspace.reduced_maxima)
    retained_workspace_bytes =
        checked_add(retained_workspace_bytes,
                    host_workspace.reduced_maxima->tensor().desc().byte_size,
                    "retained workspace bytes");
  if (host_workspace.reduced_denominators)
    retained_workspace_bytes = checked_add(
        retained_workspace_bytes,
        host_workspace.reduced_denominators->tensor().desc().byte_size,
        "retained workspace bytes");
  const auto retained_host_bytes =
      checked_add(checked_add(checked_add(host_input_bytes, output_bytes,
                                          "retained host bytes"),
                              retained_workspace_bytes, "retained host bytes"),
                  clipped_page_bytes, "retained host bytes");
  const auto transfer_bytes = checked_add(
      checked_add(host_input_bytes, clipped_page_bytes, "transfer bytes"),
      output_bytes, "transfer bytes");
  if (retained_host_bytes > limits.retained_host_bytes ||
      (device_local && transfer_bytes > limits.staging_bytes) ||
      impl->input_transfers.size() > limits.prepared_transfers)
    throw std::length_error("paged attention transfer capacity exceeded");
  const auto &output = impl->view.output->tensor();
  impl->output_handle = output;
  if (!output.storage()->is_host_storage() ||
      !output.storage()->is_host_writable())
    throw std::invalid_argument(
        "paged attention output is not writable host storage");
  if (impl->input_transfers.size() == limits.prepared_transfers ||
      impl->input_transfers.size() + 1 > limits.transfer_completions ||
      limits.command_buffers < 1 || limits.fences < 1)
    throw std::length_error("paged attention transfer capacity exceeded");
  if (transfer_id == std::numeric_limits<std::uint64_t>::max())
    throw std::invalid_argument("paged attention transfer identity overflow");
  ++transfer_id;
  impl->output_transfer = make_transfer(
      impl->output_device, 0, output.storage(), output.offset_bytes(),
      output_bytes, d2h(runtime->place(), physical_memory), transfer_id,
      identity.operation);

  prepare_attention_dispatch_resources(*impl, config, impl->view.tasks, limits,
                                       query_bytes, key_bytes, value_bytes,
                                       summary_bytes, output_bytes, sink_bytes,
                                       retained_device, false);
  return PreparedSingleGpuPagedAttention(std::move(impl));
}

static void
require_resident_tensor(const TensorHandle &tensor, const TensorDesc &expected,
                        const std::shared_ptr<VulkanRuntime> &runtime,
                        const char *name);

namespace {

struct ResidentTileBindingLimits {
  std::size_t maximum_key_tile_bytes = 0;
  std::size_t maximum_value_tile_bytes = 0;
};

ResidentTileBindingLimits bind_resident_token_tiles(
    PreparedSingleGpuPagedAttention::Impl &impl,
    const RequestPagedKvConfig &request_config,
    std::span<const PagedCachedAttentionTask> tasks, const TensorHandle &output,
    std::size_t output_bytes, std::size_t key_row, std::size_t value_row,
    const SingleGpuPagedAttentionLimits &limits,
    const TensorHandle *canvas_keys, const TensorHandle *canvas_values,
    bool compiled_range_binding, int end);

} // namespace

// Prepares one compact-MLA page reader under the same authorization and
// completion owner as ordinary resident attention. No host compact history or
// expanded physical K/V page is allocated by this path.
PreparedSingleGpuPagedAttention prepare_gpu_resident_compact_mla_attention(
    SingleGpuResidentCompactMlaAttentionSpec spec,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuPagedAttentionLimits &limits,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> route) {
  if (!runtime || !route || !spec.reservation || identity.operation == 0 ||
      identity.request_epoch == 0 || identity.transaction == 0 ||
      (!spec.authorization.live_for_preparation() &&
       !spec.authorization.candidate_published()) ||
      !spec.authorization.binds_reservation(*spec.reservation) ||
      identity.transaction != spec.authorization.transaction())
    throw std::invalid_argument("compact MLA resident authority is invalid");
  if (!spec.reservation->has_contiguous_token_prefix(spec.authorization.layer(),
                                                   spec.authorization.candidate_end()))
    throw std::invalid_argument("compact MLA requires contiguous latent and rotary planes");
  const auto &request_config = spec.authorization.config();
  const auto &layer_config = spec.authorization.layer_config();
  const auto &config = spec.task_config;
  const auto rows = static_cast<std::size_t>(config.query_rows);
  const auto heads = static_cast<std::size_t>(config.query_head_count);
  const auto latent_dim = static_cast<std::size_t>(config.key_head_dim);
  const auto value_dim = static_cast<std::size_t>(config.value_head_dim);
  if (request_config.residency_for_layer(spec.authorization.layer()) !=
          KvPageResidencyTier::Gpu ||
      (request_config.block_format && !request_config.encoded_key_only) ||
      request_config.backing_for_layer(spec.authorization.layer()) !=
          KvPageBackingKind::GpuMemory ||
      config.query_rows <= 0 || config.query_head_count <= 0 ||
      config.kv_head_count != 1 || config.key_head_dim <= 0 ||
      config.value_head_dim <= 0 || spec.nonrotary_query_width <= 0 ||
      spec.rotary_width <= 0 || layer_config.kv_head_count != 1 ||
      layer_config.key_head_dim != config.key_head_dim ||
      layer_config.value_head_dim != spec.rotary_width ||
      config.query_rows != spec.authorization.candidate_end() -
                               spec.authorization.candidate_begin() ||
      config.tile_tokens <= 0 || config.tile_tokens > 256 ||
      !std::isfinite(config.score_scale) ||
      config.score_transform != AttentionScoreTransform::None ||
      (config.visibility == PagedCachedAttentionVisibility::FullCausal &&
       config.sliding_window != 0) ||
      (config.visibility == PagedCachedAttentionVisibility::SlidingCausal &&
       config.sliding_window <= 0) ||
      spec.cache_positions.size() != rows)
    throw std::invalid_argument("compact MLA resident geometry is invalid");
  for (std::size_t row = 0; row < rows; ++row)
    if (spec.cache_positions[row] !=
        spec.authorization.candidate_begin() + static_cast<int>(row))
      throw std::invalid_argument("compact MLA cache position is invalid");

  const auto nope_dim = static_cast<std::size_t>(spec.nonrotary_query_width);
  const auto rope_dim = static_cast<std::size_t>(spec.rotary_width);
  const auto query_dim = checked_add(nope_dim, rope_dim, "compact query width");
  const auto expanded_dim =
      checked_add(nope_dim, value_dim, "compact expanded width");
  const auto query_elements =
      checked_mul(checked_mul(rows, heads, "compact queries"), query_dim,
                  "compact queries");
  const auto rotary_query_elements =
      checked_mul(checked_mul(rows, heads, "compact rotary queries"), rope_dim,
                  "compact rotary queries");
  const auto weight_elements =
      checked_mul(checked_mul(heads, expanded_dim, "compact KV-B"), latent_dim,
                  "compact KV-B");
  const auto output_elements = checked_mul(
      checked_mul(rows, heads, "compact output"), value_dim, "compact output");
  const auto query_bytes = float32_bytes(query_elements, "compact queries");
  const auto rotary_query_bytes =
      float32_bytes(rotary_query_elements, "compact rotary queries");
  const auto weight_bytes = float32_bytes(weight_elements, "compact KV-B");
  const auto weight_head_bytes =
      float32_bytes(checked_mul(expanded_dim, latent_dim, "compact KV-B head"),
            "compact KV-B head");
  const auto output_bytes = float32_bytes(output_elements, "compact output");
  require_resident_tensor(
      spec.queries,
      TensorDesc::f32({config.query_rows, config.query_head_count,
                       i64(query_dim, "compact query width")}),
      runtime, "compact query");
  require_resident_tensor(
      spec.rotary_queries,
      TensorDesc::f32({config.query_rows, config.query_head_count,
                       i64(rope_dim, "compact rotary width")}),
      runtime, "compact rotary query");
  require_resident_tensor(spec.kv_b_weight,
                          TensorDesc::f32({i64(checked_mul(heads, expanded_dim,
                                                           "compact KV-B rows"),
                                               "compact KV-B rows"),
                                           config.key_head_dim}),
                          runtime, "compact KV-B");
  require_resident_tensor(
      spec.output,
      TensorDesc::f32(
          {config.query_rows, config.query_head_count, config.value_head_dim}),
      runtime, "compact output");
  const auto output_range =
      make_exact_physical_storage_range(spec.output, 0, output_bytes);
  for (const auto &input : {std::pair{&spec.queries, query_bytes},
                            std::pair{&spec.rotary_queries, rotary_query_bytes},
                            std::pair{&spec.kv_b_weight, weight_bytes}})
    if (physical_storage_ranges_overlap(
            output_range,
            make_exact_physical_storage_range(*input.first, 0, input.second)))
      throw std::invalid_argument("compact MLA output aliases input");

  auto tasks = plan_paged_cached_attention_tasks(config, spec.cache_positions);
  const auto reductions = checked_mul(rows, heads, "compact reductions");
  if (tasks.empty() || limits.in_flight_operations < 1 ||
      rows > limits.query_rows || heads > limits.query_heads ||
      limits.kv_heads < 1 || tasks.size() > limits.tiles ||
      tasks.size() > limits.summaries || reductions > limits.reductions ||
      limits.command_buffers < 1 || limits.fences < 1)
    throw std::length_error("compact MLA operation capacity exceeded");
  if (spec.reservation->config().request != spec.authorization.request())
    throw std::invalid_argument("compact MLA request ownership differs");

  auto impl = std::make_unique<PreparedSingleGpuPagedAttention::Impl>();
  impl->gpu_authorization.emplace(std::move(spec.authorization));
  impl->gpu_reservation = spec.reservation;
  impl->fixed_buffers = impl->gpu_reservation->fixed_buffers();
  if (impl->fixed_buffers) {
    impl->invocation_arguments = spec.invocation_arguments;
    if (spec.invocation_root) {
      if (!spec.invocation_arguments)
        throw std::invalid_argument("attention root requires an invocation frame");
      validate_invocation_argument_root(*spec.invocation_root, runtime);
      impl->invocation_root = spec.invocation_root;
    }
  }
  impl->runtime = runtime;
  impl->identity = identity;
  impl->route = std::move(route);
  impl->request = impl->gpu_authorization->request();
  impl->transaction = impl->gpu_authorization->transaction();
  impl->layer = impl->gpu_authorization->layer();
  impl->query_rows = rows;
  impl->block_format = request_config.block_format;
  impl->output_handle = spec.output;
  impl->query_device = spec.queries.storage();
  impl->rotary_query_device = spec.rotary_queries.storage();
  impl->kv_b_device = spec.kv_b_weight.storage();
  impl->output_device = spec.output.storage();
  impl->query_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.queries).offset_bytes /
      sizeof(float);
  impl->rotary_query_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.rotary_queries).offset_bytes /
      sizeof(float);
  impl->kv_b_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.kv_b_weight).offset_bytes /
      sizeof(float);
  impl->output_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.output).offset_bytes /
      sizeof(float);
  impl->compact_nope_dim = nope_dim;
  impl->compact_rope_dim = rope_dim;
  impl->logical_begin = static_cast<std::size_t>(tasks.front().logical_begin);
  const auto latent_row_words = request_config.block_format
      ? kv_page_byte_layout(1, 1, config.key_head_dim, 0,
                            request_config.block_format, sizeof(float))
                .payload_bytes /
            sizeof(float)
      : latent_dim;
  if (impl->fixed_buffers && impl->invocation_arguments) {
    const auto first_unit = tasks.front().logical_begin / request_config.tokens_per_page;
    const auto last_unit = (tasks.back().logical_end - 1) / request_config.tokens_per_page;
    const auto capacity = impl->gpu_reservation->attention_recording_capacity_pages(
        static_cast<std::size_t>(last_unit - first_unit + 1));
    if (!expand_dense_summary_grid(*impl, config, tasks, capacity, limits,
                                   tasks.front().logical_begin))
      throw std::logic_error("compact MLA cannot bind its contiguous token interval");
  } else {
    impl->summary_kv_token_begin = tasks.front().logical_begin;
    impl->summary_kv_planes = impl->gpu_reservation->bind_contiguous_tokens(
        impl->layer, impl->summary_kv_token_begin, impl->gpu_authorization->candidate_end());
    if (!impl->summary_kv_planes)
      throw std::logic_error("compact MLA cannot bind its contiguous token interval");
  }
  const auto page_binding = bind_resident_token_tiles(
      *impl, request_config, tasks, spec.output, output_bytes,
      latent_row_words, rope_dim, limits, nullptr, nullptr, false,
      impl->gpu_authorization->candidate_end());
  const auto summary_bytes =
      ResidentAttentionSummaryLayout::workspace_for_tasks(tasks, value_dim);
  const auto summary_allocation_bytes = resident_summary_allocation_bytes(
      runtime, impl->gpu_reservation, summary_bytes);
  if (summary_allocation_bytes > limits.workspace_bytes ||
      summary_allocation_bytes > limits.retained_device_bytes)
    throw std::length_error("compact MLA summary workspace exceeds capacity");
  if (spec.shared_summary_storage) {
    if (!spec.shared_summary_storage->is_vulkan_storage() ||
        spec.shared_summary_storage->place() != runtime->place() ||
        spec.shared_summary_storage->capacity_bytes() <
            summary_allocation_bytes ||
        !(spec.shared_summary_storage->vulkan_buffer().usage() &
          vk::BufferUsageFlagBits::eStorageBuffer))
      throw std::invalid_argument(
          "compact MLA shared workspace is incompatible");
    impl->summary_device = spec.shared_summary_storage;
  } else {
    impl->summary_device = make_resident_summary_storage(
        runtime, impl->gpu_reservation, summary_allocation_bytes);
  }
  impl->uses_execution_summary_workspace = impl->fixed_buffers &&
      impl->summary_device == impl->fixed_buffers->execution_attention_workspace();
  prepare_attention_dispatch_resources(
      *impl, config, tasks, limits,
      std::max({query_bytes, rotary_query_bytes, weight_head_bytes}),
      page_binding.maximum_key_tile_bytes,
      page_binding.maximum_value_tile_bytes, summary_bytes, output_bytes, 0,
      summary_allocation_bytes, false);
  impl->retain_resident_source(std::move(spec), limits);
  return PreparedSingleGpuPagedAttention(std::move(impl));
}

// Validates a borrowed typed device tensor before its allocation is pinned by
// the prepared page-native command. The runtime object itself is the device
// authority; matching a name or a coincidentally equal physical ID is not.
static void
require_resident_tensor(const TensorHandle &tensor, const TensorDesc &expected,
                        const std::shared_ptr<VulkanRuntime> &runtime,
                        const char *name) {
  if (!tensor.is_valid() || tensor.desc() != expected ||
      tensor.offset_bytes() % tensor_dtype_size(expected.dtype) != 0 ||
      !tensor.storage()->is_vulkan_storage() ||
      tensor.storage()->vulkan_buffer().runtime().get() != runtime.get() ||
      !(tensor.storage()->vulkan_buffer().usage() &
        vk::BufferUsageFlagBits::eStorageBuffer))
    throw std::invalid_argument(std::string("resident attention ") + name +
                                " is not an exact typed device tensor");
}

namespace {

// Validate and pin the physical owner's planes once. Each explicit task
// describes a subrange of those planes or of the read-only canvas inputs.
ResidentTileBindingLimits bind_resident_token_tiles(
    PreparedSingleGpuPagedAttention::Impl &impl,
    const RequestPagedKvConfig &request_config,
    std::span<const PagedCachedAttentionTask> tasks, const TensorHandle &output,
    std::size_t output_bytes, std::size_t key_row, std::size_t value_row,
    const SingleGpuPagedAttentionLimits &limits,
    const TensorHandle *canvas_keys, const TensorHandle *canvas_values,
    bool compiled_range_binding, int end) {
  const int unit_tokens = request_config.tokens_per_page;
  const int token_capacity = impl.gpu_reservation->request_token_capacity(impl.request);
  const auto layout = request_config.token_layout(impl.layer);
  const auto unit = layout.prefix(unit_tokens);
  if (token_capacity) {
    const auto prefix = impl.gpu_reservation->strided_owner_prefix(impl.layer);
    if (!prefix || prefix->published_tokens != token_capacity ||
        prefix->references < static_cast<std::size_t>(token_capacity / unit_tokens) ||
        prefix->key_stride != unit.keys || prefix->value_stride != unit.values)
      throw std::invalid_argument("resident attention needs a contiguous KV owner");
    const auto &root = *prefix->origin;
    const auto output_slice = tensor_handle_to_vulkan_buffer_range(output);
    const auto extent = layout.prefix(token_capacity);
    const auto overlaps_output = [&](const VulkanDeviceBuffer &buffer, std::size_t offset,
                                     std::size_t bytes) {
      return buffer.storage_identity() == output_slice.buffer.storage_identity() &&
          offset < output_slice.offset_bytes + output_bytes &&
          output_slice.offset_bytes < offset + bytes;
    };
    if (overlaps_output(root.block->keys, root.key_offset_bytes, extent.keys) ||
        overlaps_output(root.block->values, root.value_offset_bytes, extent.values))
      throw std::invalid_argument("resident attention output aliases KV storage");
  }
  if (impl.summary_kv_planes)
    return {unit.keys, unit.values};

  const auto visible_pages = visible_resident_pages(
      tasks, token_capacity, unit_tokens,
      canvas_keys ? end : std::numeric_limits<int>::max());
  if (visible_pages > limits.visible_pages)
    throw std::length_error("resident attention visible allocation units exceed capacity");
  const auto wrap = [&](const VulkanDeviceBuffer &buffer,
                        const std::optional<VulkanKvPageLocation> &location) {
    return impl.fixed_buffers
        ? impl.fixed_buffers->buffer_storage(location->buffer_id)
        : TensorStorage::make_vulkan(impl.runtime->place(),
                                    TensorMemoryKind::GpuDeviceLocal, buffer);
  };
  const auto bind = [&](int begin, int end) {
    auto planes = impl.gpu_reservation->bind_contiguous_tokens(impl.layer, begin, end);
    if (!planes || planes->leases.empty())
      throw std::invalid_argument("resident attention cannot bind its visible KV interval");
    return planes;
  };
  const int begin = tasks.front().logical_begin / unit_tokens * unit_tokens;
  if (compiled_range_binding) {
    impl.compiled_kv_planes = bind(begin, end);
    const auto &bound = *impl.compiled_kv_planes;
    const auto &origin = *bound.leases.front();
    impl.task_key_devices.push_back(wrap(bound.keys.buffer, origin.key_location));
    impl.task_value_devices.push_back(wrap(bound.values.buffer, origin.value_location));
    return {unit.keys, unit.values};
  }

  std::shared_ptr<TensorStorage> key_storage, value_storage;
  if (begin < end && visible_pages) {
    impl.resident_kv_token_begin = begin;
    impl.resident_kv_planes = bind(begin, end);
    const auto &bound = *impl.resident_kv_planes;
    const auto &origin = *bound.leases.front();
    key_storage = wrap(bound.keys.buffer, origin.key_location);
    value_storage = wrap(bound.values.buffer, origin.value_location);
  }
  ResidentTileBindingLimits result{};
  impl.task_key_devices.reserve(tasks.size());
  impl.task_value_devices.reserve(tasks.size());
  impl.task_kv_tiles.reserve(tasks.size());
  impl.task_key_offsets.reserve(tasks.size());
  impl.task_value_offsets.reserve(tasks.size());
  for (const auto &task : tasks) {
    if (canvas_keys && task.logical_begin >= end) {
      const auto row = static_cast<std::size_t>(task.logical_begin - end);
      impl.task_key_devices.push_back(canvas_keys->storage());
      impl.task_value_devices.push_back(canvas_values->storage());
      impl.task_kv_tiles.push_back(std::nullopt);
      const auto offset_in_floats = [&](const TensorHandle &tensor, std::size_t stride) {
        return checked_add(
            tensor_handle_to_vulkan_buffer_range(tensor).offset_bytes / sizeof(float),
            checked_mul(row, stride, "canvas KV row offset"), "canvas KV offset");
      };
      impl.task_key_offsets.push_back(offset_in_floats(*canvas_keys, key_row));
      impl.task_value_offsets.push_back(offset_in_floats(*canvas_values, value_row));
      result.maximum_key_tile_bytes =
          std::max(result.maximum_key_tile_bytes, canvas_keys->desc().byte_size);
      result.maximum_value_tile_bytes =
          std::max(result.maximum_value_tile_bytes, canvas_values->desc().byte_size);
      continue;
    }

    const int tile_begin = task.logical_begin / unit_tokens * unit_tokens;
    if (task.logical_begin < begin || task.logical_begin >= task.logical_end ||
        task.logical_end > end || task.logical_end - tile_begin > unit_tokens ||
        !impl.resident_kv_planes)
      throw std::invalid_argument("resident attention tile exceeds its backing interval");
    const auto &planes = *impl.resident_kv_planes;
    const auto offset = layout.prefix(tile_begin - begin);
    const auto extent = layout.prefix(std::min(unit_tokens, end - tile_begin));
    const auto key_start = checked_add(planes.keys.offset_bytes, offset.keys, "resident key tile");
    const auto value_start = checked_add(planes.values.offset_bytes, offset.values, "resident value tile");
    const auto row = static_cast<std::size_t>(task.logical_begin - tile_begin);
    impl.task_key_devices.push_back(key_storage);
    impl.task_value_devices.push_back(value_storage);
    impl.task_kv_tiles.push_back(PreparedSingleGpuPagedAttention::Impl::ResidentTileBinding{
        tile_begin, key_start, value_start, extent.keys, extent.values});
    const auto key_offset = checked_mul(row, key_row, "resident key offset");
    const auto value_offset = checked_mul(row, value_row, "resident value offset");
    impl.task_key_offsets.push_back(impl.block_format ? key_offset
        : checked_add(key_start / sizeof(float), key_offset, "resident key offset"));
    impl.task_value_offsets.push_back(request_config.value_block_format() ? value_offset
        : checked_add(value_start / sizeof(float), value_offset, "resident value offset"));
    result.maximum_key_tile_bytes = std::max(result.maximum_key_tile_bytes, extent.keys);
    result.maximum_value_tile_bytes = std::max(result.maximum_value_tile_bytes, extent.values);
  }
  return result;
}

} // namespace

// Prepares attention over the retained K/V planes and explicit canvas input.
PreparedSingleGpuPagedAttention prepare_gpu_resident_paged_attention(
    SingleGpuResidentPagedAttentionSpec spec,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuPagedAttentionLimits &limits,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> route) {
  if (!runtime || !route || !spec.reservation || identity.operation == 0 ||
      identity.request_epoch == 0 || identity.transaction == 0 ||
      (!spec.authorization.live_for_preparation() &&
       !spec.authorization.candidate_published()) ||
      !spec.authorization.binds_reservation(*spec.reservation) ||
      identity.transaction != spec.authorization.transaction())
    throw std::invalid_argument("resident attention authority is invalid");
  const auto &request_config = spec.authorization.config();
  const auto &layer_config = spec.authorization.layer_config();
  const auto &config = spec.config;
  const bool canvas = config.bidirectional_canvas;
  if (canvas != spec.authorization.reads_prefix_only() ||
      canvas != spec.canvas_keys.has_value() ||
      canvas != spec.canvas_values.has_value() ||
      (canvas && (request_config.block_format || spec.latent_layout ||
                  spec.defer_decode_cohort_dispatch || spec.batch_prefill_rows ||
                  !spec.image_block_ends.empty() || spec.invocation_arguments ||
                  spec.invocation_root)))
    throw std::invalid_argument("resident read-only canvas inputs are inconsistent");
  if (request_config.block_format && spec.latent_layout &&
      !request_config.encoded_key_only)
    throw std::invalid_argument(
        "encoded GPU KV fixed/compiled/latent attention is not yet available");
  if (request_config.encoded_key_only &&
      (!spec.latent_layout || spec.attention_sinks))
    throw std::invalid_argument("encoded compact GPU KV requires latent rotary "
                                "attention without sinks");
  validate_resident_latent_layout(spec, runtime);
  const auto physical_value_dim = spec.latent_layout
                                      ? spec.latent_layout->rotary_width
                                      : config.value_head_dim;
  if (request_config.residency_for_layer(spec.authorization.layer()) !=
          KvPageResidencyTier::Gpu ||
      request_config.backing_for_layer(spec.authorization.layer()) !=
          KvPageBackingKind::GpuMemory ||
      config.query_rows <= 0 || config.query_head_count <= 0 ||
      config.kv_head_count != layer_config.kv_head_count ||
      config.key_head_dim != layer_config.key_head_dim ||
      physical_value_dim != layer_config.value_head_dim ||
      config.query_head_count % config.kv_head_count != 0 ||
      (spec.image_block_ends.empty() &&
       config.query_rows != spec.authorization.candidate_end() -
                                spec.authorization.candidate_begin()) ||
      config.tile_tokens <= 0 || config.tile_tokens > 256 ||
      !std::isfinite(config.score_scale) ||
      (config.score_transform == AttentionScoreTransform::Softcap &&
       (!std::isfinite(config.score_transform_param) ||
        config.score_transform_param <= 0.0f)) ||
      (config.score_transform != AttentionScoreTransform::None &&
       config.score_transform != AttentionScoreTransform::Softcap) ||
      (config.visibility != PagedCachedAttentionVisibility::FullCausal &&
       config.visibility != PagedCachedAttentionVisibility::SlidingCausal) ||
      (config.visibility == PagedCachedAttentionVisibility::FullCausal &&
       config.sliding_window != 0) ||
      (config.visibility == PagedCachedAttentionVisibility::SlidingCausal &&
       config.sliding_window <= 0) ||
      spec.cache_positions.size() !=
          static_cast<std::size_t>(config.query_rows))
    throw std::invalid_argument("resident attention geometry is invalid");
  validate_resident_image_visibility(spec);
  const auto query_begin = spec.image_block_ends.empty()
                               ? spec.authorization.candidate_begin()
                               : spec.cache_positions.front();
  for (std::size_t row = 0; row < spec.cache_positions.size(); ++row)
    if (spec.cache_positions[row] !=
        query_begin + static_cast<std::int64_t>(row))
      throw std::invalid_argument(
          "resident attention cache position is invalid");
  if (!spec.selected_attention && spec.computation_mode == ComputationMode::Performance &&
      !fused_resident_attention_supported(spec, runtime))
    throw std::invalid_argument(
        "fused resident attention is unsupported by this device or page");

  const auto rows = static_cast<std::size_t>(config.query_rows);
  const auto heads = static_cast<std::size_t>(config.query_head_count);
  const auto kv_heads = static_cast<std::size_t>(config.kv_head_count);
  const auto key_dim = static_cast<std::size_t>(config.key_head_dim);
  const auto value_dim = static_cast<std::size_t>(config.value_head_dim);
  const auto key_row = checked_mul(kv_heads, key_dim, "resident key row");
  const auto value_row =
      checked_mul(kv_heads, static_cast<std::size_t>(physical_value_dim),
                  "resident value row");
  const auto query_elements = checked_mul(
      checked_mul(rows, heads, "resident query"), key_dim, "resident query");
  const auto output_elements =
      checked_mul(checked_mul(rows, heads, "resident output"), value_dim,
                  "resident output");
  // Float32 Correctness modules require the same advertised float controls
  // as reduced-storage selection. Validate before allocating or compiling a
  // pipeline; a primitive caller cannot bypass the module's requirements.
  const auto selection = select_vulkan_activation_storage(
      activation_storage_mode_from_dtype(spec.queries.desc().dtype),
      spec.computation_mode, runtime->capability_snapshot());
  const auto query_bytes = vulkan_activation_bytes(selection, query_elements);
  const auto output_bytes = float32_bytes(output_elements, "resident output");
  require_resident_tensor(
      spec.queries,
      TensorDesc(
          vulkan_activation_dtype(selection),
          {config.query_rows, config.query_head_count, config.key_head_dim}),
      runtime, "query");
  require_resident_tensor(
      spec.output,
      TensorDesc::f32(
          {config.query_rows, config.query_head_count, config.value_head_dim}),
      runtime, "output");
  if (canvas) {
    require_resident_tensor(
        *spec.canvas_keys, TensorDesc::f32(
            {config.query_rows, config.kv_head_count, config.key_head_dim}),
        runtime, "canvas key");
    require_resident_tensor(
        *spec.canvas_values, TensorDesc::f32(
            {config.query_rows, config.kv_head_count, config.value_head_dim}),
        runtime, "canvas value");
  }
  const auto sink_bytes =
      spec.attention_sinks ? float32_bytes(heads, "resident sink") : 0;
  if (spec.attention_sinks)
    require_resident_tensor(*spec.attention_sinks,
                            TensorDesc::f32({config.query_head_count}), runtime,
                            "sink");

  if (spec.reservation->config().request != spec.authorization.request())
    throw std::invalid_argument("resident attention request ownership differs");
  const bool direct_compiled_pages = spec.defer_decode_cohort_dispatch;
  const auto reductions = checked_mul(rows, heads, "resident reductions");
  if (limits.in_flight_operations < 1 ||
      rows > limits.query_rows || heads > limits.query_heads ||
      kv_heads > limits.kv_heads ||
      (!spec.selected_attention && !direct_compiled_pages &&
       (reductions > limits.reductions ||
        limits.command_buffers < 1 || limits.fences < 1)))
    throw std::length_error("resident attention operation capacity exceeded");
  const bool fused_summary = fused_resident_attention_supported(spec, runtime);
  auto impl = std::make_unique<PreparedSingleGpuPagedAttention::Impl>();
  impl->gpu_authorization.emplace(std::move(spec.authorization));
  impl->gpu_reservation = spec.reservation;
  impl->fixed_buffers = impl->gpu_reservation->fixed_buffers();
  if (impl->fixed_buffers) {
    impl->invocation_arguments = spec.invocation_arguments;
    if (spec.invocation_root) {
      if (!spec.invocation_arguments)
        throw std::invalid_argument("attention root requires an invocation frame");
      validate_invocation_argument_root(*spec.invocation_root, runtime);
      impl->invocation_root = spec.invocation_root;
    }
  }
  impl->runtime = runtime;
  impl->identity = identity;
  impl->route = std::move(route);
  impl->request = impl->gpu_authorization->request();
  impl->transaction = impl->gpu_authorization->transaction();
  impl->layer = impl->gpu_authorization->layer();
  impl->query_rows = rows;
  impl->block_format = request_config.block_format;
  impl->fused_summary = fused_summary;
  impl->explicit_noncausal_tiles = canvas || !spec.image_block_ends.empty();
  // The ordinary reader can still be selected for a wide causal prefill.
  // Group compatible rows there to avoid a secondary command per row/tile.
  impl->batch_prefill_rows =
      (spec.batch_prefill_rows || rows > kLegacyCompiledPrefillRows) &&
      static_cast<bool>(impl->fixed_buffers) &&
      rows > 1 && !spec.defer_decode_cohort_dispatch &&
      !impl->explicit_noncausal_tiles && !spec.latent_layout;
  impl->computation_mode = spec.computation_mode;
  impl->activation = {
      selection.implementation, VulkanActivationStorageImplementation::Float32,
      spec.computation_mode, selection.element_bytes, sizeof(float)};
  impl->evaluation_owned_command = spec.evaluation_owned_fence;
  impl->output_handle = spec.output;
  impl->query_device = spec.queries.storage();
  impl->output_device = spec.output.storage();
  impl->query_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.queries).offset_bytes /
      selection.element_bytes;
  if (spec.latent_layout) {
    impl->compiled_rotary_dim =
        static_cast<std::size_t>(spec.latent_layout->rotary_width);
    impl->rotary_query_device = spec.latent_layout->rotary_queries.storage();
    impl->rotary_query_base_offset =
        tensor_handle_to_vulkan_buffer_range(spec.latent_layout->rotary_queries)
            .offset_bytes /
        selection.element_bytes;
  }
  impl->output_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.output).offset_bytes /
      sizeof(float);
  if (spec.attention_sinks) {
    impl->sink_device = spec.attention_sinks->storage();
    impl->sink_base_offset =
        tensor_handle_to_vulkan_buffer_range(*spec.attention_sinks)
            .offset_bytes /
        sizeof(float);
  }
  const auto output_range =
      make_exact_physical_storage_range(spec.output, 0, output_bytes);
  if (physical_storage_ranges_overlap(
          output_range,
          make_exact_physical_storage_range(spec.queries, 0, query_bytes)) ||
      (spec.attention_sinks &&
       physical_storage_ranges_overlap(
           output_range, make_exact_physical_storage_range(
                             *spec.attention_sinks, 0, sink_bytes))) ||
      (spec.latent_layout &&
       physical_storage_ranges_overlap(
           output_range,
           make_exact_physical_storage_range(
               spec.latent_layout->rotary_queries, 0,
               spec.latent_layout->rotary_queries.desc().byte_size))))
    throw std::invalid_argument("resident attention output aliases input");
  if (canvas)
    for (const auto *tensor : {&*spec.canvas_keys, &*spec.canvas_values})
      if (physical_storage_ranges_overlap(
              output_range, make_exact_physical_storage_range(
                                *tensor, 0, tensor->desc().byte_size)))
        throw std::invalid_argument("resident attention output aliases canvas KV");
  if (spec.selected_attention) {
    const auto &selected_work = *spec.selected_attention;
    if (!selected_work.prepare || !selected_work.workspace_bytes ||
        selected_work.workspace_bytes > limits.workspace_bytes || canvas ||
        spec.latent_layout || spec.defer_decode_cohort_dispatch || spec.attention_sinks ||
        !spec.image_block_ends.empty() || config.key_head_dim != config.value_head_dim ||
        config.visibility != PagedCachedAttentionVisibility::FullCausal ||
        config.score_transform != AttentionScoreTransform::None ||
        selection.element_bytes != sizeof(float))
      throw std::invalid_argument("selected GPU attention geometry is invalid");
    auto &selected = impl->selected_reader.emplace();
    selected.kv = bind_vulkan_qwen4_sparse_kv(
        *impl->gpu_authorization, *impl->gpu_reservation, selected_work.page_table);
    if (selected.kv.view.page_count > limits.visible_pages)
      throw std::length_error("selected GPU attention page table exceeds capacity");
    auto dispatches = selected_work.prepare(selected.kv.view);
    if (dispatches.empty())
      throw std::logic_error("selected GPU attention has no prepared stages");
    selected.stages.reserve(dispatches.size());
    selected.stage_views.reserve(dispatches.size());
    for (auto &dispatch : dispatches) {
      selected.stages.emplace_back(std::move(dispatch));
      selected.stage_views.push_back(&selected.stages.back());
    }
    impl->prepared_placement_generation = spec.reservation->placement_generation(impl->layer);
    if (!spec.evaluation_owned_fence) {
      prepare_selected_attention_secondaries(*impl);
      impl->committed_command = runtime->acquire_command_buffer(VulkanCommandBufferKind::Primary);
      impl->committed_fence = runtime->acquire_fence();
      auto access = impl->committed_command.acquire_host_access();
      access.reset_command_buffer();
      auto command = access.command_buffer();
      command.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
      replay_attention_commands(*impl, command);
      command.end();
    }
    return PreparedSingleGpuPagedAttention(std::move(impl));
  }
  const bool compiled_range_binding =
      direct_compiled_pages && !canvas && !impl->explicit_noncausal_tiles;
  std::vector<PagedCachedAttentionTask> expanded_tasks;
  if (rows > 1 && !direct_compiled_pages && impl->fixed_buffers &&
      impl->invocation_arguments && !impl->explicit_noncausal_tiles) {
    const auto first_end = impl->gpu_authorization->candidate_begin() + 1;
    const auto first_token = config.sliding_window
        ? std::max(0, first_end - config.sliding_window) : 0;
    const auto first_page = first_token / request_config.tokens_per_page;
    const auto last_page = (impl->gpu_authorization->candidate_end() - 1) /
                           request_config.tokens_per_page;
    const auto capacity = impl->gpu_reservation->attention_recording_capacity_pages(
        static_cast<std::size_t>(last_page - first_page + 1));
    expand_dense_summary_grid(*impl, config, expanded_tasks, capacity, limits,
                              first_token);
  }
  std::optional<ResidentPagedAttentionTaskPlan> local_plan;
  std::span<const PagedCachedAttentionTask> tasks = expanded_tasks;
  auto canonical_task_count = tasks.size();
  if (!impl->summary_token_tiles) {
    const auto *plan = spec.task_plan.get();
    if (!plan || !plan->matches(config, spec.cache_positions,
                               request_config.tokens_per_page,
                               direct_compiled_pages, spec.image_block_ends)) {
      local_plan.emplace(config, spec.cache_positions, request_config.tokens_per_page,
                         direct_compiled_pages, spec.image_block_ends);
      plan = &*local_plan;
    }
    tasks = plan->tasks();
    canonical_task_count = plan->canonical_task_count();
  }
  if (tasks.empty() || canonical_task_count > limits.tiles ||
      (!direct_compiled_pages && tasks.size() > limits.summaries))
    throw std::length_error("resident attention operation capacity exceeded");
  impl->logical_begin = static_cast<std::size_t>(tasks.front().logical_begin);
  const auto page_binding = [&] {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanResidentPageBinding);
    return bind_resident_token_tiles(*impl, request_config, tasks,
                                    spec.output, output_bytes, key_row,
                                    value_row, limits,
                                    canvas ? &*spec.canvas_keys : nullptr,
                                    canvas ? &*spec.canvas_values : nullptr,
                                    compiled_range_binding,
                                    canvas ? impl->gpu_authorization->candidate_begin()
                                           : impl->gpu_authorization->candidate_end());
  }();
  const auto compiled = !impl->explicit_noncausal_tiles && !impl->summary_token_tiles && [&] {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanCompiledTaskVerification);
    return try_prepare_decode_block_resources(
        *impl, config, tasks, limits, query_bytes, output_bytes, sink_bytes,
        spec.evaluation_owned_fence, spec.defer_decode_cohort_dispatch,
        compiled_range_binding);
  }();
  if (compiled)
    return PreparedSingleGpuPagedAttention(std::move(impl));
  if (spec.defer_decode_cohort_dispatch)
    throw std::invalid_argument(
        "deferred decode cohort attention cannot form a decode block");
  // Only standalone execution expands mutable capacity tiles. Retained
  // compiled readers borrow the immutable logical inventory above directly.
  if (!impl->summary_token_tiles) {
    expanded_tasks.assign(tasks.begin(), tasks.end());
    expand_current_summary_grid(*impl, config, expanded_tasks, limits);
    tasks = expanded_tasks;
  }
  const auto summary_bytes =
      ResidentAttentionSummaryLayout::workspace_for_tasks(tasks, value_dim);
  const auto summary_allocation_bytes = resident_summary_allocation_bytes(
      runtime, impl->gpu_reservation, summary_bytes);
  if (summary_allocation_bytes > limits.workspace_bytes ||
      summary_allocation_bytes > limits.retained_device_bytes)
    throw std::length_error("resident attention workspace exceeds capacity");
  if (spec.shared_summary_storage) {
    if (!spec.shared_summary_storage->is_vulkan_storage() ||
        spec.shared_summary_storage->place() != runtime->place() ||
        spec.shared_summary_storage->capacity_bytes() <
            summary_allocation_bytes ||
        !(spec.shared_summary_storage->vulkan_buffer().usage() &
          vk::BufferUsageFlagBits::eStorageBuffer))
      throw std::invalid_argument(
          "resident attention shared workspace is incompatible");
    impl->summary_device = spec.shared_summary_storage;
  } else {
    impl->summary_device = make_resident_summary_storage(
        runtime, impl->gpu_reservation, summary_allocation_bytes);
  }
  impl->uses_execution_summary_workspace = impl->fixed_buffers &&
      impl->summary_device == impl->fixed_buffers->execution_attention_workspace();
  prepare_attention_dispatch_resources(
      *impl, config, tasks, limits, query_bytes,
      page_binding.maximum_key_tile_bytes,
      page_binding.maximum_value_tile_bytes, summary_bytes, output_bytes,
      sink_bytes, summary_allocation_bytes, spec.evaluation_owned_fence);
  impl->retain_resident_source(std::move(spec), limits);
  return PreparedSingleGpuPagedAttention(std::move(impl));
}

static void validate_committed_paged_attention(
    const SingleGpuCommittedPagedAttentionSpec &spec) {
  if (!spec.reservation || spec.committed_tokens <= 0 ||
      spec.config.query_rows != 1 || spec.config.bidirectional_canvas ||
      spec.layer < 0 || spec.layer >= spec.reservation->config().layer_count)
    throw std::invalid_argument("committed attention request shape");
  const auto &owner = spec.reservation->config();
  const auto &geometry = owner.layer(spec.layer);
  const auto &config = spec.config;
  if (owner.backing_for_layer(spec.layer) != KvPageBackingKind::GpuMemory ||
      owner.encoded_key_only || config.kv_head_count != geometry.kv_head_count ||
      config.key_head_dim != geometry.key_head_dim ||
      config.value_head_dim != geometry.value_head_dim ||
      config.query_head_count <= 0 ||
      config.query_head_count % config.kv_head_count ||
      !std::isfinite(config.score_scale))
    throw std::invalid_argument("committed attention KV geometry");
}

std::size_t gpu_committed_q10_attention_parameter_bytes(std::size_t members) {
  const auto words = CompiledAttentionParameterLayout::parameter_metadata_prefix_words(
      members, 1);
  if (!words)
    throw std::overflow_error("committed Q10 attention parameter words");
  return checked_mul(words.value(), sizeof(std::uint32_t),
                     "committed Q10 attention parameter bytes");
}

std::optional<SingleGpuCommittedQ10AttentionBatch>
prepare_gpu_committed_q10_attention_batch(
    std::span<const SingleGpuCommittedPagedAttentionSpec *const> members,
    const VulkanBufferSlice &query, const VulkanBufferSlice &output,
    const VulkanBufferSlice &parameters, const VulkanBufferSlice &scratch) {
  if (members.empty())
    process_fatal_invariant("committed Q10 attention has no members");
  const auto &first = *members.front();
  validate_committed_paged_attention(first);
  const auto &runtime = first.reservation->runtime();
  const auto &config = first.config;
  const auto &capability = runtime->capability_snapshot();
  if (!capability.integer_dot || config.key_head_dim > 512 ||
      config.compact_rotary_head_dim || config.full_attention_image_blocks ||
      config.score_transform != AttentionScoreTransform::None)
    return std::nullopt;

  for (const auto *member : members) {
    validate_committed_paged_attention(*member);
    if (member->reservation->runtime() != runtime || member->config != config ||
        member->computation_mode != ComputationMode::Performance ||
        member->reservation->config().block_format != KvBlockFormat::Q10_32_F32)
      return std::nullopt;
  }
  const auto query_words = static_cast<std::size_t>(config.query_head_count) *
                           config.key_head_dim;
  const auto output_words = static_cast<std::size_t>(config.query_head_count) *
                            config.value_head_dim;
  const auto parameter_bytes = gpu_committed_q10_attention_parameter_bytes(members.size());
  const auto valid_view = [&](const VulkanBufferSlice &view, std::size_t bytes) {
    return view.buffer.is_valid() && view.buffer.runtime() == runtime &&
        view.offset_bytes % sizeof(std::uint32_t) == 0 &&
        view.size_bytes >= bytes && view.offset_bytes <= view.buffer.size() &&
        view.size_bytes <= view.buffer.size() - view.offset_bytes;
  };
  if (!valid_view(query, query_words * members.size() * sizeof(float)) ||
      !valid_view(output, output_words * members.size() * sizeof(float)) ||
      !valid_view(parameters, parameter_bytes))
    process_fatal_invariant("committed Q10 attention activation or parameter grant");
  const auto aliases = [](const VulkanBufferSlice &lhs, const VulkanBufferSlice &rhs) {
    return lhs.buffer.storage_identity() == rhs.buffer.storage_identity() &&
        lhs.offset_bytes < rhs.offset_bytes + rhs.size_bytes &&
        rhs.offset_bytes < lhs.offset_bytes + lhs.size_bytes;
  };
  if (aliases(query, output) || aliases(parameters, query) || aliases(parameters, output))
    process_fatal_invariant("committed Q10 attention activation or parameter alias");

  constexpr auto header_words = CompiledAttentionParameterLayout::parameter_header_words;
  constexpr auto record_words = CompiledAttentionParameterLayout::parameter_layer_record_words;
  const auto stride_word = members.size() * header_words;
  std::vector<std::uint32_t> bank(parameter_bytes / sizeof(std::uint32_t));
  // All roots include the current byte origin. These word positions follow
  // paged_attention_compiled_current_roots.glsl's fixed, shaped bank ABI.
  const auto store_root = [](std::span<std::uint32_t> words, std::size_t high,
                             std::size_t low, const VulkanBufferSlice &slice) {
    const auto address = slice.buffer.device_address() + slice.offset_bytes;
    words[low] = static_cast<std::uint32_t>(address);
    words[high] = static_cast<std::uint32_t>(address >> 32);
  };
  constexpr int tile_tokens = 16;
  const int window = config.visibility == PagedCachedAttentionVisibility::SlidingCausal
      ? config.sliding_window : 0;
  if (window < 0 ||
      (config.visibility == PagedCachedAttentionVisibility::SlidingCausal && !window))
    process_fatal_invariant("committed Q10 attention sliding window");
  SingleGpuCommittedQ10AttentionBatch batch;
  std::vector<VulkanBufferSlice> operands{query, output, parameters};
  std::size_t longest_prefix = 0;
  CompiledDecodeCohortPushConstants push{};
  const auto &layout = first.reservation->config().token_layout(first.layer);
  const auto row = layout.prefix(1);
  push.key_row_stride = u32(row.keys / sizeof(std::uint32_t), "Q10 key row stride");
  push.value_row_stride = u32(row.values / sizeof(std::uint32_t), "Q10 value row stride");
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = *members[index];
    const int count = window ? std::min(window, member.committed_tokens)
                             : member.committed_tokens;
    const int begin = member.committed_tokens - count;
    // A token view can start inside a physical allocation unit. The shader
    // uses dense logical tiles relative to that view, not to the original KV
    // base. No bytes outside the committed window participate in attention.
    auto planes = member.reservation->bind_contiguous_tokens(
        member.layer, begin, member.committed_tokens);
    const auto &member_layout = member.reservation->config().token_layout(member.layer);
    const auto member_row = member_layout.prefix(1);
    if (!planes || planes->leases.empty() || row.keys != member_row.keys ||
        row.values != member_row.values ||
        !valid_view(planes->keys, member_row.keys * count) ||
        !valid_view(planes->values, member_row.values * count))
      process_fatal_invariant("committed Q10 attention lacks its retained KV interval");
    auto record = std::span(bank).subspan(stride_word + index * record_words, record_words);
    for (const auto *plane : {&planes->keys, &planes->values})
      if (aliases(*plane, output) || aliases(*plane, parameters) ||
          (scratch.buffer.is_valid() && aliases(*plane, scratch)))
        process_fatal_invariant("committed Q10 attention writable operand aliases KV");
    record[0] = push.key_row_stride * tile_tokens;
    record[1] = push.value_row_stride * tile_tokens;
    record[10] = count;
    store_root(record, 8, 18, planes->keys);
    store_root(record, 9, 19, planes->values);
    bank[index * header_words + 1] = count;
    bank[index * header_words + 3] = 1;
    longest_prefix = std::max(longest_prefix, static_cast<std::size_t>(count));
    operands.push_back(planes->keys);
    operands.push_back(planes->values);
    std::ranges::move(planes->leases, std::back_inserter(batch.leases));
  }
  auto common = std::span(bank).subspan(stride_word, record_words);
  common[CompiledAttentionParameterLayout::score_scale_word] =
      std::bit_cast<std::uint32_t>(config.score_scale);
  store_root(common, 3, 14, query);
  store_root(common, 4, 15, output);
  const auto split_policy = VulkanAttentionSplitCandidateParameters{};
  const auto partitions = std::min(kCommittedQ10AttentionMaxPartitions,
      1 + (longest_prefix - 1) / split_policy.tokens_per_partition);
  if (partitions > 1) {
    const auto layout = VulkanAttentionSplitScratchLayout::plan(
        partitions, members.size(), output_words, config.query_head_count,
        sizeof(float));
    if (!valid_view(scratch, layout.total_bytes) || aliases(scratch, query) ||
        aliases(scratch, output) || aliases(scratch, parameters))
      process_fatal_invariant("committed Q10 attention split workspace grant");
    auto statistics = scratch;
    statistics.offset_bytes += layout.statistics_offset;
    statistics.size_bytes = layout.statistics_bytes;
    store_root(common, 12, 23, output);
    store_root(common, 4, 15, scratch);
    store_root(common, 11, 22, statistics);
    operands.push_back(scratch);
  }
  {
    VulkanBufferHostAccess access(parameters.buffer, parameters.offset_bytes,
                                  parameter_bytes);
    std::memcpy(access.data(), bank.data(), parameter_bytes);
  }

  push.key_dim = config.key_head_dim;
  push.value_dim = config.value_head_dim;
  // In the compiled ABI this word is the common upper bound. Each member
  // also supplies an exact token count and a capacity relative to its root.
  push.token_count = u32(longest_prefix, "committed Q10 attention visible tokens");
  push.tokens_per_page = tile_tokens;
  const auto parameter_address = parameters.buffer.device_address() + parameters.offset_bytes;
  push.key_offset = static_cast<std::uint32_t>(parameter_address);
  push.value_offset = static_cast<std::uint32_t>(parameter_address >> 32);
  push.value_page_stride = u32(stride_word, "committed Q10 attention stride word");
  push.query_head_count = config.query_head_count;
  push.kv_head_count = config.kv_head_count;
  push.member_count = u32(members.size(), "committed Q10 attention members");
  push.query_member_stride = u32(query_words, "committed Q10 query stride");
  push.output_member_stride = u32(output_words, "committed Q10 output stride");
  push.query_rows = 1;
  push.split_count = u32(partitions, "committed Q10 attention partitions");
  detail::SingleGpuFloat32InternalShaderDispatchSpec shader;
  shader.runtime = runtime;
  shader.operands = std::move(operands);
  shader.push_constants = std::as_bytes(std::span(&push, 1));
  shader.groups = {push.query_head_count, push.member_count, push.split_count};
  shader.correlation.packed_rows = members.size();
  shader.workload.rows = members.size();
  shader.kernel = VulkanKernelId::Gemma4MtpCommittedQ10Attention;
  shader.pipeline_variant = partitions > 1
      ? VulkanComputePipelineVariant::PagedAttentionDispatch
      : VulkanComputePipelineVariant::Canonical;
  shader.shader_words = partitions > 1
      ? std::span<const std::uint32_t>(kGemma4MtpCommittedQ10SplitSpv)
      : std::span<const std::uint32_t>(kGemma4MtpCommittedQ10Spv);
  batch.dispatches[0] = detail::prepare_single_gpu_float32_internal_shader(shader);
  batch.dispatches[0].set_transformer_stage(VulkanTransformerStage::FusedAttention);
  batch.dispatch_count = 1;
  if (partitions > 1) {
    shader.kernel = VulkanKernelId::Gemma4MtpCommittedQ10AttentionReduce;
    shader.shader_words = kPagedAttentionCompiledDecodeFixedSplitReduceSpv;
    shader.groups.z = 1;
    batch.dispatches[1] = detail::prepare_single_gpu_float32_internal_shader(shader);
    batch.dispatches[1].set_transformer_stage(VulkanTransformerStage::FusedAttention);
    batch.dispatch_count = 2;
  }
  return batch;
}

SingleGpuPagedAttentionLimits plan_gpu_committed_paged_attention_limits(
    const SingleGpuCommittedPagedAttentionSpec &spec) {
  validate_committed_paged_attention(spec);
  const std::array position{spec.committed_tokens - 1};
  return plan_resident_attention_limits(spec.config, position, spec.reservation,
      spec.reservation->runtime(), /*batch_heads=*/true, false, nullptr, {},
      /*dense_token_tiles=*/false, /*exact_tiles=*/true);
}

PreparedSingleGpuPagedAttention prepare_gpu_committed_paged_attention(
    SingleGpuCommittedPagedAttentionSpec spec,
    SingleGpuPagedAttentionIdentity identity,
    std::shared_ptr<SingleGpuPagedAttentionCompletionRoute> route) {
  const auto limits = plan_gpu_committed_paged_attention_limits(spec);
  if (!route || !identity.operation || !identity.request_epoch ||
      identity.transaction)
    throw std::invalid_argument("committed attention execution identity");
  if (!spec.summary_workspace)
    spec.summary_workspace = spec.reservation->prepared_attention_workspace_storage(
        limits.workspace_bytes);
  if (!spec.summary_workspace)
    throw std::invalid_argument("committed attention execution funding");
  const auto &runtime = spec.reservation->runtime();
  const auto &request = spec.reservation->config();
  const auto &config = spec.config;
  const std::array position{spec.committed_tokens - 1};
  const ResidentPagedAttentionTaskPlan plan(
      config, position, request.tokens_per_page, false);
  const auto tasks = plan.tasks();
  require_resident_tensor(spec.queries,
      TensorDesc::f32({1, config.query_head_count, config.key_head_dim}),
      runtime, "committed query");
  require_resident_tensor(spec.output,
      TensorDesc::f32({1, config.query_head_count, config.value_head_dim}),
      runtime, "committed output");
  if (!spec.summary_workspace->is_vulkan_storage() ||
      spec.summary_workspace->vulkan_buffer().runtime() != runtime ||
      spec.summary_workspace->capacity_bytes() < limits.workspace_bytes ||
      !(spec.summary_workspace->vulkan_buffer().usage() &
        vk::BufferUsageFlagBits::eStorageBuffer))
    throw std::invalid_argument("committed attention summary workspace");
  if (physical_storage_ranges_overlap(
          make_exact_physical_storage_range(spec.output, 0, spec.output.desc().byte_size),
          make_exact_physical_storage_range(spec.queries, 0, spec.queries.desc().byte_size)))
    throw std::invalid_argument("committed attention output aliases its query");
  auto impl = std::make_unique<PreparedSingleGpuPagedAttention::Impl>();
  impl->gpu_reservation = spec.reservation;
  impl->fixed_buffers = spec.reservation->fixed_buffers();
  impl->runtime = runtime;
  impl->identity = identity;
  impl->route = std::move(route);
  impl->request = request.request;
  impl->layer = spec.layer;
  impl->logical_begin = static_cast<std::size_t>(tasks.front().logical_begin);
  impl->query_rows = 1;
  impl->block_format = request.block_format;
  impl->fused_summary = spec.computation_mode == ComputationMode::Performance &&
      supports_fused_gpu_resident_attention(runtime->capability_snapshot(),
                                            request.tokens_per_page);
  impl->computation_mode = spec.computation_mode;
  impl->activation = {VulkanActivationStorageImplementation::Float32,
                      VulkanActivationStorageImplementation::Float32,
                      spec.computation_mode, sizeof(float), sizeof(float)};
  impl->output_handle = spec.output;
  impl->query_device = spec.queries.storage();
  impl->output_device = spec.output.storage();
  impl->summary_device = std::move(spec.summary_workspace);
  impl->uses_execution_summary_workspace = impl->fixed_buffers &&
      impl->summary_device == impl->fixed_buffers->execution_attention_workspace();
  impl->query_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.queries).offset_bytes / sizeof(float);
  impl->output_base_offset =
      tensor_handle_to_vulkan_buffer_range(spec.output).offset_bytes / sizeof(float);
  const auto workspace = ResidentAttentionSummaryLayout::workspace_for_tasks(
      tasks, config.value_head_dim);
  const auto page_binding = bind_resident_token_tiles(
      *impl, request, tasks, spec.output, spec.output.desc().byte_size,
      static_cast<std::size_t>(config.kv_head_count) * config.key_head_dim,
      static_cast<std::size_t>(config.kv_head_count) * config.value_head_dim,
      limits, nullptr, nullptr, false, spec.committed_tokens);
  // The read-only assistant attention uses the runtime's existing command
  // pool. Its exact queue completion governs when these leases can return.
  impl->committed_command = runtime->acquire_command_buffer();
  impl->committed_fence = runtime->acquire_fence();
  prepare_attention_dispatch_resources(
      *impl, config, tasks, limits, spec.queries.desc().byte_size,
      page_binding.maximum_key_tile_bytes, page_binding.maximum_value_tile_bytes,
      workspace, spec.output.desc().byte_size, 0, limits.workspace_bytes, false);
  return PreparedSingleGpuPagedAttention(std::move(impl));
}

// The caller excludes simultaneous movement and, after admission, holds its
// authority mutex. Unchanged location costs O(1), without GPU work or a wait.
// A moved individual value reruns canonical preparation (O(pages + dispatches))
// before submit/composition. An enclosing recording must retire its own handed-
// off commands/formed cohort; replacing only this child would leave it stale.
void PreparedSingleGpuPagedAttention::refresh_unsubmitted_resident_preparation() {
  if (!impl_)
    return;
  auto &p = *impl_;
  if (p.selected_reader) {
    const auto generation = p.gpu_reservation->placement_generation(p.layer);
    if (generation != p.prepared_placement_generation) {
      auto &kv = p.selected_reader->kv;
      kv = bind_vulkan_qwen4_sparse_kv(*p.gpu_authorization, *p.gpu_reservation,
                                     kv.view.page_table);
      p.prepared_placement_generation = generation;
    }
    return;
  }
  if (!p.resident_source)
    return;
  const auto address = p.summary_device->vulkan_buffer().device_address() +
                       p.summary_device->vulkan_base_offset_bytes();
  if (address == p.prepared_summary_address &&
      p.gpu_reservation->placement_generation(p.layer) ==
          p.prepared_placement_generation)
    return;
  if (p.state != Impl::State::Prepared || p.decode_cohort ||
      !p.retained_compute.empty())
    throw std::logic_error(
        "relocated attention needs enclosing composition rebuild");
  const bool admitted = p.admitted;
  auto source = std::move(*p.resident_source);
  auto authorization = std::move(*p.gpu_authorization);
  auto summary = p.summary_device;
  const auto runtime = p.runtime;
  const auto limits = p.resident_limits;
  const auto identity = p.identity;
  const auto route = p.route;
  // Transfer admission with the one-shot grant; clearing it here permits the
  // old unsubmitted dispatches to retire without cancelling the logical step.
  // No submission exists, so no GPU completion must be observed.
  p.admitted = false;
  impl_.reset();
  *this = std::visit([&](auto spec) {
    spec.authorization = std::move(authorization);
    spec.shared_summary_storage = std::move(summary);
    if constexpr (std::is_same_v<decltype(spec),
                                 SingleGpuResidentPagedAttentionSpec>)
      return prepare_gpu_resident_paged_attention(
          std::move(spec), runtime, limits, identity, route);
    else
      return prepare_gpu_resident_compact_mla_attention(
          std::move(spec), runtime, limits, identity, route);
  }, std::move(source));
  impl_->admitted = admitted;
}

void SingleGpuPagedAttentionAuthority::prepare(
    PreparedSingleGpuPagedAttention prepared) noexcept {
  // The incoming value is private to this call; any cold re-preparation can
  // run before the authority mutex. Its unchanged location check is O(1).
  try {
    prepared.refresh_unsubmitted_resident_preparation();
  } catch (...) {
    process_fatal_current_exception(
        "resident attention relocation preparation failed", {});
  }
  // O(1) ownership/state publication; cold preparation above holds no lock.
  // No allocation, driver call, callback or completion wait in this scope.
  std::lock_guard lock(mutex_);
  if (prepared_.impl_ || completion_in_progress_ || !prepared)
    admitted_fault();
  prepared_ = std::move(prepared);
  prepared_.impl_->admitted = true;
  snapshot_.prepared = true;
}

void SingleGpuPagedAttentionAuthority::
    refresh_unsubmitted_resident_preparation() noexcept {
  try {
    prepared_.refresh_unsubmitted_resident_preparation();
  } catch (...) {
    process_fatal_current_exception(
        "resident attention relocation preparation failed", {});
  }
}

bool SingleGpuPagedAttentionAuthority::try_form_decode_cohort(
    std::span<SingleGpuPagedAttentionAuthority *> members,
    std::span<PreparedVulkanKvCandidateWrite *> candidates,
    SingleGpuCompiledDecodeAttention *compiled, const TensorHandle *parameters,
    bool *compiled_built, bool *compiled_reused, bool *compiled_candidate_write,
    std::size_t parameter_row,
    const VulkanBufferSlice *fallback_arguments,
    const VulkanBufferSlice *parameter_root) noexcept {
  if (members.empty() || members.size() > 32 ||
      candidates.size() != members.size())
    return false;
  // Member locks protect the ownership transfer into one cohort of M members.
  // O(M*M) duplicate/member checks, plus O(sum(P+D)) canonical re-preparation only
  // for relocated individuals with P pages/D dispatches. Cold driver calls
  // may occur; no GPU completion is waited for here.
  std::vector<std::unique_lock<std::mutex>> locks;
  std::vector<PreparedSingleGpuPagedAttention *> prepared;
  locks.reserve(members.size());
  prepared.reserve(members.size());
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member || std::find(members.begin(), members.begin() + index,
                             member) != members.begin() + index)
      return false;
    locks.emplace_back(member->mutex_);
    if (!member->snapshot_.prepared || member->snapshot_.submitted ||
        !member->prepared_.impl_)
      return false;
    member->refresh_unsubmitted_resident_preparation();
    prepared.push_back(&member->prepared_);
  }
  return PreparedSingleGpuPagedAttention::try_form_decode_cohort(
      prepared, candidates, compiled, parameters, compiled_built,
      compiled_reused, compiled_candidate_write, parameter_row,
      fallback_arguments, parameter_root);
}

void SingleGpuPagedAttentionAuthority::replay_decode_cohort(
    std::span<SingleGpuPagedAttentionAuthority *> members,
    vk::CommandBuffer command,
    std::optional<SingleGpuCompiledDecodeAttention::DiagnosticQueries> phase_queries) noexcept {
  // O(M^2 + K) host work under member locks: duplicate checks and M provider
  // checks, then K selected kernel calls/barriers. No GPU completion is read
  // here. Handle views were captured before the primary's pool-lane access.
  if (!command || members.empty() || members.size() > 32)
    admitted_fault();
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(members.size());
  std::shared_ptr<PreparedSingleGpuPagedAttention::Impl::DecodeCohort> cohort;
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member || std::find(members.begin(), members.begin() + index,
                             member) != members.begin() + index)
      admitted_fault();
    locks.emplace_back(member->mutex_);
    auto *prepared = member->prepared_.impl_.get();
    if (!member->snapshot_.prepared || member->snapshot_.submitted ||
        !prepared ||
        prepared->state !=
            PreparedSingleGpuPagedAttention::Impl::State::Prepared ||
        prepared->decode_cohort_index != index || !prepared->decode_cohort)
      admitted_fault();
    if (!cohort)
      cohort = prepared->decode_cohort;
    else if (cohort != prepared->decode_cohort)
      admitted_fault();
  }
  if (cohort->members != members.size())
    admitted_fault();
  try {
    if (cohort->compiled) {
      if (!cohort->compiled->recording->recorded || cohort->compiled->recording->compiled_commands.empty())
        admitted_fault();
      const auto &current = *cohort->compiled;
      if (current.parameter_root) {
        record_vulkan_invocation_roots(
            command, *current.parameter_root,
            std::as_bytes(std::span(current.parameter_root_values)));
      }
      using Point = SingleGpuCompiledDecodeAttention::DiagnosticPoint;
      const auto stamp = [&](Point point) {
        if (phase_queries)
          command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                                 phase_queries->first,
                                 phase_queries->second + static_cast<std::uint32_t>(point));
      };
      const auto barrier = [&](vk::PipelineStageFlags source_stage,
                               vk::PipelineStageFlags target_stage,
                               vk::AccessFlags source, vk::AccessFlags target) {
        const vk::MemoryBarrier visibility(source, target);
        command.pipelineBarrier(source_stage, target_stage, {}, 1, &visibility,
                                0, nullptr, 0, nullptr);
      };
      const auto &recording = *current.recording;
      std::size_t index = 0;
      stamp(Point::InputBegin);
      barrier(vk::PipelineStageFlagBits::eTransfer |
                  vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eHost,
              vk::PipelineStageFlagBits::eComputeShader,
              vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite |
                  vk::AccessFlagBits::eHostWrite,
              vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
      stamp(Point::InputVisible);
      if (recording.writes_candidate) {
        cohort->candidate_write_dispatch.execute_retained_secondary(
            command, recording.compiled_handles.at(index++));
        stamp(Point::CandidatePublished);
        barrier(vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader,
                vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
      } else {
        stamp(Point::CandidatePublished);
      }
      stamp(Point::AttentionBegin);
      cohort->dispatch.execute_retained_secondary(
          command, recording.compiled_handles.at(index++));
      if (recording.split_reduce_pipeline) {
        stamp(Point::SplitPartialEnd);
        barrier(vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader,
                vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
        stamp(Point::SplitReductionBegin);
        VulkanRetainedKernelQueryScope::execute_unowned_secondary(
            command, recording.compiled_handles.at(index++),
            vulkan_kernel_identity(recording.generic_split
                ? VulkanKernelId::PagedKvCompiledDecodeCohortSplitReduce
                : VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8SplitReduce));
      }
      stamp(Point::AttentionEnd);
      barrier(vk::PipelineStageFlagBits::eComputeShader,
              vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader,
              vk::AccessFlagBits::eShaderWrite,
              vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eShaderRead);
      stamp(Point::OutputVisible);
      if (index != recording.compiled_commands.size())
        admitted_fault();
    } else {
      if (cohort->parameter_root) {
        const std::array address{cohort->parameter_address};
        record_vulkan_invocation_roots(
            command, *cohort->parameter_root, std::as_bytes(std::span(address)));
      }
      if (!cohort->retained_compute.empty())
        cohort->dispatch.execute_retained_secondary(
            command, cohort->retained_compute.front());
      else
        replay_decode_cohort_compute(*cohort, command);
    }
  } catch (...) {
    admitted_fault();
  }
  std::lock_guard cohort_lock(cohort->mutex);
  if (cohort->physical_submitted || cohort->pending_members)
    admitted_fault();
  if (cohort->compiled && cohort->writes_candidate)
    cohort->candidate_write_dispatch.mark_submitted();
  cohort->dispatch.mark_submitted();
  cohort->physical_submitted = true;
  cohort->pending_members = members.size();
}

bool SingleGpuPagedAttentionAuthority::compiled_decode_cohort_matches(
    std::span<SingleGpuPagedAttentionAuthority *> members,
    const SingleGpuCompiledDecodeAttention &compiled) noexcept {
  if (!compiled.impl_ || members.empty() || members.size() > 32)
    return false;
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(members.size());
  std::shared_ptr<PreparedSingleGpuPagedAttention::Impl::DecodeCohort> cohort;
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member || std::find(members.begin(), members.begin() + index,
                             member) != members.begin() + index)
      return false;
    locks.emplace_back(member->mutex_);
    auto *prepared = member->prepared_.impl_.get();
    if (!member->snapshot_.prepared || member->snapshot_.submitted ||
        !prepared ||
        prepared->state !=
            PreparedSingleGpuPagedAttention::Impl::State::Prepared ||
        prepared->decode_cohort_index != index || !prepared->decode_cohort)
      return false;
    if (!cohort)
      cohort = prepared->decode_cohort;
    else if (cohort != prepared->decode_cohort)
      return false;
  }
  std::lock_guard cohort_lock(cohort->mutex);
  return cohort->members == members.size() && !cohort->physical_submitted &&
         !cohort->pending_members && cohort->compiled == compiled.impl_ &&
         cohort->compiled->recording->recorded &&
         !cohort->compiled->recording->compiled_commands.empty();
}

void SingleGpuPagedAttentionAuthority::adopt_retained_decode_cohort(
    std::span<SingleGpuPagedAttentionAuthority *> members) noexcept {
  if (members.empty() || members.size() > 32)
    admitted_fault();
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(members.size());
  std::shared_ptr<PreparedSingleGpuPagedAttention::Impl::DecodeCohort> cohort;
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member || std::find(members.begin(), members.begin() + index,
                             member) != members.begin() + index)
      admitted_fault();
    locks.emplace_back(member->mutex_);
    auto *prepared = member->prepared_.impl_.get();
    if (!member->snapshot_.prepared || member->snapshot_.submitted ||
        !prepared ||
        prepared->state !=
            PreparedSingleGpuPagedAttention::Impl::State::Prepared ||
        prepared->decode_cohort_index != index || !prepared->decode_cohort)
      admitted_fault();
    if (!cohort)
      cohort = prepared->decode_cohort;
    else if (cohort != prepared->decode_cohort)
      admitted_fault();
  }
  std::lock_guard cohort_lock(cohort->mutex);
  if (cohort->members != members.size() || cohort->physical_submitted ||
      cohort->pending_members || !cohort->compiled ||
      !cohort->compiled->recording->recorded || cohort->compiled->recording->compiled_commands.empty())
    admitted_fault();
  // The retained primary already executes the generation-owned secondary.
  // Only the fresh token's logical dispatches and completion membership need
  // to adopt that physical submission.
  if (cohort->writes_candidate)
    cohort->candidate_write_dispatch.mark_submitted();
  cohort->dispatch.mark_submitted();
  cohort->physical_submitted = true;
  cohort->pending_members = members.size();
}

vk::CommandBuffer
SingleGpuPagedAttentionAuthority::prepare_decode_cohort_command(
    std::span<SingleGpuPagedAttentionAuthority *> members) noexcept {
  if (members.empty() || members.size() > 32)
    admitted_fault();
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(members.size());
  std::shared_ptr<PreparedSingleGpuPagedAttention::Impl::DecodeCohort> cohort;
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member || std::find(members.begin(), members.begin() + index,
                             member) != members.begin() + index)
      admitted_fault();
    locks.emplace_back(member->mutex_);
    auto *prepared = member->prepared_.impl_.get();
    if (!member->snapshot_.prepared || member->snapshot_.submitted ||
        !prepared || !prepared->decode_cohort ||
        prepared->decode_cohort_index != index)
      admitted_fault();
    if (!cohort)
      cohort = prepared->decode_cohort;
    else if (cohort != prepared->decode_cohort)
      admitted_fault();
  }
  std::lock_guard cohort_lock(cohort->mutex);
  if (cohort->members != members.size() || cohort->physical_submitted ||
      cohort->pending_members || !cohort->command_buffer || cohort->compiled)
    admitted_fault();
  cohort->dispatch.mark_submitted();
  cohort->physical_submitted = true;
  cohort->pending_members = members.size();
  return *cohort->command_buffer;
}

void SingleGpuPagedAttentionAuthority::submit() noexcept { submit_after({}); }

void SingleGpuPagedAttentionAuthority::submit_with_candidate(
    PreparedVulkanKvCandidateWrite &candidate) noexcept {
  // Protect this individual until its queue identity is installed. Relocation
  // adds O(P+D) re-preparation only when needed; ordinary submit has O(D)
  // dispatch bookkeeping, driver calls and the existing runtime queue lock.
  std::lock_guard lock(mutex_);
  if (!prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    admitted_fault();
  refresh_unsubmitted_resident_preparation();
  auto &p = *prepared_.impl_;
  if (!p.gpu_authorization || p.gpu_authorization->candidate_published() ||
      !candidate.matches_attention_composition(p.request, p.transaction,
                                               p.layer) ||
      !candidate.ready_for_attention_composition(p.runtime) ||
      !p.input_transfers.empty())
    admitted_fault();
  try {
    std::vector<vk::CommandBuffer> commands;
    commands.reserve(candidate.composition_command_count() + 1);
    candidate.append_attention_composition_commands(commands);
    commands.push_back(p.committed_command
                           ? p.committed_command.submission_handle()
                           : *p.command_buffer);
    candidate.mark_attention_composition_pending();
    if (p.committed_command)
      p.committed_command.mark_submitted();
    vk::SubmitInfo submit({}, {}, commands);
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::VulkanQueueSubmission);
      std::lock_guard runtime_lock(p.runtime->queue_mutex());
      if (p.committed_fence)
        p.runtime->reset_fence_for_submission(p.committed_fence);
      const auto fence = p.committed_fence ? *p.committed_fence : *p.fence;
      p.queue_submission = p.runtime->prepare_queue_submission_locked(fence);
      p.runtime->submit_compute_queue(submit, fence);
      p.runtime->finish_queue_submission_locked(p.queue_submission);
    }
    candidate.mark_attention_composition_submitted(p.queue_submission);
  } catch (...) {
    admitted_fault();
  }
  for (auto &dispatch : p.dispatches)
    dispatch.mark_submitted();
  if (p.selected_reader)
    PreparedSingleGpuTransformerGemm::mark_retained_cohort_phase_submitted(
        p.selected_reader->stage_views, 1, p.queue_submission);
  p.runtime->instrumentation().batched_queue_submission_count.fetch_add(
      1, std::memory_order_relaxed);
  p.runtime->instrumentation().batched_command_buffer_count.fetch_add(
      candidate.composition_command_count() + 1, std::memory_order_relaxed);
  p.state = PreparedSingleGpuPagedAttention::Impl::State::Submitted;
  snapshot_.submitted = true;
}

bool SingleGpuPagedAttentionAuthority::ready_for_transformer_composition(
    const std::shared_ptr<VulkanRuntime> &runtime) const noexcept {
  std::lock_guard lock(mutex_);
  return prepared_.impl_ && runtime && prepared_.impl_->runtime == runtime &&
         prepared_.impl_->gpu_authorization &&
         (!prepared_.impl_->decode_cohort_dispatch_deferred ||
          (!prepared_.impl_->compiled_rotary_dim &&
           prepared_.impl_->query_rows == 1) ||
          prepared_.impl_->decode_cohort) &&
         !prepared_.impl_->gpu_authorization->candidate_published() &&
         prepared_.impl_->input_transfers.empty() &&
         prepared_.impl_->state ==
             PreparedSingleGpuPagedAttention::Impl::State::Prepared;
}

std::shared_ptr<TensorStorage>
SingleGpuPagedAttentionAuthority::shared_resident_workspace_for_composition()
    const noexcept {
  std::lock_guard lock(mutex_);
  return prepared_.resident_workspace();
}

vk::CommandBuffer
SingleGpuPagedAttentionAuthority::prepare_command_for_transformer_composition()
    noexcept {
  // Serialize the current command handoff. O(1) normally; a physical move
  // adds O(P+D) re-preparation and driver calls, without a completion wait.
  std::lock_guard lock(mutex_);
  if (!prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared ||
      (!prepared_.impl_->command_buffer && !prepared_.impl_->committed_command))
    admitted_fault();
  if (prepared_.impl_->decode_cohort)
    admitted_fault();
  refresh_unsubmitted_resident_preparation();
  return prepared_.impl_->committed_command
             ? prepared_.impl_->committed_command.submission_handle()
             : *prepared_.impl_->command_buffer;
}

void SingleGpuPagedAttentionAuthority::prepare_retained_compute(
    std::vector<VulkanRetainedComputeCommand> &commands,
    const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache> &cache) {
  // O(dispatches + cache capacity * key length), plus cold Vulkan recording
  // and O(pages + dispatches) re-preparation only after a physical move.
  // This provider is unsubmitted; independent providers have distinct locks.
  std::lock_guard lock(mutex_);
  if (!prepared_.impl_ ||
      prepared_.impl_->state != PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    throw std::logic_error("retained attention compute is not preparable");
  refresh_unsubmitted_resident_preparation();
  auto &p = *prepared_.impl_;
  if (p.selected_reader) {
    prepare_selected_attention_secondaries(p);
    const auto &secondaries = p.selected_reader->secondaries;
    commands.insert(commands.end(), secondaries.begin(), secondaries.end());
    return;
  }
  check_attention_summary_workspace(p);
  std::unique_lock<std::mutex> cohort_lock;
  auto *handles = &p.retained_compute;
  if (p.decode_cohort) {
    auto &cohort = *p.decode_cohort;
    cohort_lock = std::unique_lock(cohort.mutex);
    if (cohort.compiled) {
      if (!cohort.retained_compute.empty())
        return;
      for (const auto &command : cohort.compiled->recording->compiled_commands) {
        commands.push_back(command);
        cohort.retained_compute.push_back(command->submission_handle());
      }
      return;
    }
    if (cohort.physical_submitted || cohort.pending_members)
      throw std::logic_error("retained attention cohort already submitted");
    handles = &cohort.retained_compute;
  }
  if (!handles->empty())
    return;
  // The deferred individual reader normally materializes these bindings at
  // first encoding. Resolve them through that same owner before lookup so the
  // key describes its actual selected pipeline and logical dispatch.
  if (!p.decode_cohort && p.decode_block) {
    if (p.decode_cohort_dispatch_deferred)
      prepare_decode_block_dispatch(p);
    if (!p.decode_block_pipeline)
      prepare_decode_block_resources(p);
  }
  // BDA bodies have no descriptor pins, regardless of table presence.
  const bool cacheable = cache &&
      (p.decode_cohort ? p.decode_cohort->fixed_push.has_value()
       : p.decode_block ? p.fixed_decode_block_push.has_value()
                        : p.sealed_summary || p.sealed_compact_summary);
  std::vector<SingleGpuRetainedFloat32CommandBinding> key;
  const auto append = [&](const auto &pipeline, const auto &dispatch,
                          const auto &push) {
    SingleGpuRetainedFloat32CommandBinding part;
    part.pipeline = pipeline->pipeline();
    part.kernel = dispatch.record().kernel.id();
    part.kernel_revision = dispatch.record().kernel.revision();
    part.workgroups = dispatch.record().workgroups;
    const auto *bytes = reinterpret_cast<const std::byte *>(&push);
    part.push_constants.assign(bytes, bytes + sizeof(push));
    key.push_back(std::move(part));
  };
  if (cacheable) {
    if (p.decode_cohort) {
      const auto &cohort = *p.decode_cohort;
      append(cohort.pipeline, cohort.dispatch, *cohort.fixed_push);
    } else if (p.decode_block) {
      append(p.decode_block_pipeline, p.dispatches.front(), *p.fixed_decode_block_push);
    } else {
      const auto summaries = !p.sealed_summary_push.empty()
          ? p.sealed_summary_push.size() : p.sealed_compact_summary_push.size();
      key.reserve(p.dispatches.size());
      for (std::size_t index = 0; index < summaries; ++index)
        if (p.sealed_summary)
          append(p.summary_pipeline, p.dispatches[index],
                 p.sealed_summary_push[index]);
        else
          append(p.summary_pipeline, p.dispatches[index],
                 p.sealed_compact_summary_push[index]);
      for (std::size_t index = 0; index < p.fixed_reduce_push.size(); ++index)
        append(p.reduce_pipeline, p.dispatches[summaries + index],
               p.fixed_reduce_push[index]);
    }
    const bool found = cache->select_attention(
        *p.runtime,
        {{reinterpret_cast<std::uintptr_t>(p.runtime.get()),
          SingleGpuRetainedCommandCache::RecordingKind::OrdinaryAttention,
          ordinary_attention_recording_encoding(key)}},
        [](const auto &record) {
          return std::all_of(record.ordinary_commands.begin(),
                          record.ordinary_commands.end(),
                          SingleGpuRetainedCommandCache::command_available_for_pinning);
        },
        [&](const auto &record) {
          for (const auto &command : record->ordinary_commands) {
            commands.push_back(command);
            handles->push_back(command->submission_handle());
          }
        });
    if (found) {
      if (p.decode_cohort)
        p.decode_cohort->dispatch.adopt_retained_encoding();
      else
        for (auto &dispatch : p.dispatches)
          dispatch.adopt_retained_encoding();
      return;
    }
  }
  const auto count = p.decode_cohort || p.decode_block ? std::size_t{1}
                                                       : p.dispatches.size();
  const auto summary_count = p.compact_summary_push.empty()
                                 ? p.summary_push.size()
                                 : p.compact_summary_push.size();
  std::vector<VulkanRetainedComputeCommand> selected;
  selected.reserve(count);
  handles->reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    auto lease = p.runtime->acquire_command_buffer(VulkanCommandBufferKind::Secondary);
    {
      auto access = lease.acquire_host_access();
      access.reset_command_buffer();
      const auto command = access.command_buffer();
      const vk::CommandBufferInheritanceInfo inheritance;
      command.begin(vk::CommandBufferBeginInfo(
          vk::CommandBufferUsageFlagBits::eSimultaneousUse, &inheritance));
      if (p.decode_cohort) {
        auto &cohort = *p.decode_cohort;
        command.bindPipeline(vk::PipelineBindPoint::eCompute,
                             cohort.pipeline->pipeline());
        command.pushConstants(cohort.pipeline->pipeline_layout(),
                              vk::ShaderStageFlagBits::eCompute, 0,
                              sizeof(*cohort.fixed_push), &*cohort.fixed_push);
        cohort.dispatch.encode_retained_secondary(command);
      } else {
        if (p.decode_block)
          bind_decode_block(p, command);
        else if (index < summary_count) {
          command.bindPipeline(vk::PipelineBindPoint::eCompute,
                               p.summary_pipeline->pipeline());
          push_summary_constants(p, command, index);
        } else {
          command.bindPipeline(vk::PipelineBindPoint::eCompute,
                               p.reduce_pipeline->pipeline());
          command.pushConstants(p.reduce_pipeline->pipeline_layout(),
                                vk::ShaderStageFlagBits::eCompute, 0,
                                sizeof(FixedReducePushConstants),
                                &p.fixed_reduce_push.at(index - summary_count));
        }
        p.dispatches[index].encode_retained_secondary(command);
      }
      command.end();
      handles->push_back(command);
    }
    lease.retain_kernel_queries({}, 0, 0);
    auto retained = std::make_shared<VulkanCommandBufferLease>(std::move(lease));
    selected.push_back(retained);
    commands.push_back(std::move(retained));
  }
  if (cacheable) {
    auto record = std::make_shared<SingleGpuAttentionRecording>();
    record->runtime = p.runtime;
    record->ordinary_compute = std::move(key);
    record->ordinary_commands = std::move(selected);
    cache->remember_attention(record);
  }
}

void SingleGpuPagedAttentionAuthority::replay_into_transformer_composition(
    vk::CommandBuffer command) noexcept {
  // Protect the prepared individual while recording D dispatches into its
  // parent. O(D), plus O(P+D) cold re-preparation for a moved P-page input.
  // Driver recording/compilation and existing runtime locks may occur; this
  // scope does not wait for GPU completion. Driver latency is unbounded here.
  std::lock_guard lock(mutex_);
  if (!command || !prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    admitted_fault();
  if (prepared_.impl_->decode_cohort)
    admitted_fault();
  try {
    refresh_unsubmitted_resident_preparation();
    replay_attention_commands(*prepared_.impl_, command);
  } catch (...) {
    admitted_fault();
  }
}

void SingleGpuPagedAttentionAuthority::
    mark_transformer_composition_pending() noexcept {
  std::lock_guard lock(mutex_);
  if (!prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    admitted_fault();
  if (prepared_.impl_->decode_cohort) {
    std::lock_guard cohort_lock(prepared_.impl_->decode_cohort->mutex);
    auto &cohort = *prepared_.impl_->decode_cohort;
    if (!cohort.physical_submitted || !cohort.pending_members)
      admitted_fault();
    --cohort.pending_members;
  } else {
    for (auto &dispatch : prepared_.impl_->dispatches)
      dispatch.mark_submitted();
  }
}

void SingleGpuPagedAttentionAuthority::mark_transformer_composition_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  std::lock_guard lock(mutex_);
  if (!submission || !prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    admitted_fault();
  prepared_.impl_->queue_submission = submission;
  if (prepared_.impl_->selected_reader)
    PreparedSingleGpuTransformerGemm::mark_retained_cohort_phase_submitted(
        prepared_.impl_->selected_reader->stage_views, 1, submission);
  prepared_.impl_->state =
      PreparedSingleGpuPagedAttention::Impl::State::Submitted;
  snapshot_.submitted = true;
}

void SingleGpuPagedAttentionAuthority::submit_after(
    const VulkanKvCandidateQueuePredecessor &predecessor) noexcept {
  // Protect the command and queue identity. O(D) dispatch bookkeeping plus
  // the existing input transfers/queue lock; a moved resident individual adds
  // O(P+D) canonical re-preparation before any submission.
  std::lock_guard lock(mutex_);
  if (!prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    admitted_fault();
  refresh_unsubmitted_resident_preparation();
  auto &p = *prepared_.impl_;
  if (p.gpu_authorization && !p.gpu_authorization->reads_prefix_only() &&
      !p.gpu_authorization->candidate_published()) {
    if (predecessor.request != p.request ||
        predecessor.transaction != p.transaction ||
        predecessor.layer != p.layer ||
        predecessor.runtime_identity != p.runtime->runtime_identity() ||
        predecessor.device_identity != p.runtime->physical_device_identity())
      admitted_fault();
  } else if (predecessor.request.value != 0 || predecessor.transaction != 0 ||
             predecessor.layer != -1 || predecessor.runtime_identity != 0 ||
             predecessor.device_identity != 0) {
    admitted_fault();
  }
  for (auto &transfer : p.input_transfers) {
    if (transfer.execute() != PreparedVulkanTransferOutcome::Success)
      admitted_fault();
    auto completion = transfer.take_completion();
    completion.acknowledge();
  }
  try {
    const auto command = p.committed_command
                             ? p.committed_command.submission_handle()
                             : *p.command_buffer;
    if (p.committed_command)
      p.committed_command.mark_submitted();
    vk::SubmitInfo submit(0, nullptr, nullptr, 1, &command);
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::VulkanQueueSubmission);
      std::lock_guard runtime_lock(p.runtime->queue_mutex());
      if (p.committed_fence)
        p.runtime->reset_fence_for_submission(p.committed_fence);
      const auto fence = p.committed_fence ? *p.committed_fence : *p.fence;
      p.queue_submission = p.runtime->prepare_queue_submission_locked(fence);
      p.runtime->submit_compute_queue(submit, fence);
      p.runtime->finish_queue_submission_locked(p.queue_submission);
    }
  } catch (...) {
    admitted_fault();
  }
  for (auto &dispatch : p.dispatches)
    dispatch.mark_submitted();
  if (p.selected_reader)
    PreparedSingleGpuTransformerGemm::mark_retained_cohort_phase_submitted(
        p.selected_reader->stage_views, 1, p.queue_submission);
  p.state = PreparedSingleGpuPagedAttention::Impl::State::Submitted;
  snapshot_.submitted = true;
}

void SingleGpuPagedAttentionAuthority::complete() noexcept {
  (void)wait_for_completion();
  complete_after_wait();
}

VulkanQueueCompletionAuthority
SingleGpuPagedAttentionAuthority::wait_for_completion() noexcept {
  PreparedSingleGpuPagedAttention::Impl *p = nullptr;
  {
    std::lock_guard lock(mutex_);
    if (completion_in_progress_ || completion_waited_ || !prepared_.impl_ ||
        prepared_.impl_->state !=
            PreparedSingleGpuPagedAttention::Impl::State::Submitted)
      admitted_fault();
    completion_in_progress_ = true;
    p = prepared_.impl_.get();
  }
  VulkanQueueCompletionAuthority completion;
  try {
    const auto covered_operations =
        p->decode_cohort
            ? (p->decode_cohort->compiled ? std::size_t{2} : std::size_t{1})
            : p->selected_reader ? p->selected_reader->stages.size()
                                 : p->dispatches.size();
    const auto cohort_members =
        p->decode_cohort ? p->decode_cohort->members : std::size_t{1};
    completion = p->runtime->wait_for_queue_submission(
        p->queue_submission, ExecutionDiagnosticFenceRole::PagedAttention,
        covered_operations, cohort_members);
    if (!completion)
      admitted_fault();
  } catch (...) {
    admitted_fault();
  }
  {
    std::lock_guard lock(mutex_);
    if (!completion_in_progress_ || completion_waited_ ||
        prepared_.impl_.get() != p)
      admitted_fault();
    completion_waited_ = true;
    if (p->selected_reader)
      p->selected_reader->completion = completion;
  }
  return completion;
}

void SingleGpuPagedAttentionAuthority::complete_covered(
    const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  {
    std::lock_guard lock(mutex_);
    if (completion_in_progress_ || completion_waited_ || !prepared_.impl_ ||
        prepared_.impl_->state !=
            PreparedSingleGpuPagedAttention::Impl::State::Submitted ||
        !covering_completion.covers(prepared_.impl_->queue_submission))
      admitted_fault();
    completion_in_progress_ = true;
    completion_waited_ = true;
    if (prepared_.impl_->selected_reader)
      prepared_.impl_->selected_reader->completion = covering_completion;
  }
  complete_after_wait();
}

void SingleGpuPagedAttentionAuthority::complete_after_wait() noexcept {
  PreparedSingleGpuPagedAttention completing;
  {
    std::lock_guard lock(mutex_);
    if (!completion_in_progress_ || !completion_waited_ || !prepared_.impl_ ||
        prepared_.impl_->state !=
            PreparedSingleGpuPagedAttention::Impl::State::Submitted)
      admitted_fault();
    completing = std::move(prepared_);
  }
  // The completion owner retains every buffer and authorization after the
  // typed queue wait. Snapshot readers never waited behind that fence and do
  // not wait behind the D2H transfer; prepare cannot reuse the authority until
  // settlement finishes.
  auto &p = *completing.impl_;
  if (p.committed_command)
    p.committed_command.mark_settled();
  for (auto &dispatch : p.dispatches)
    dispatch.consume_after_completion();
  if (p.selected_reader)
    PreparedSingleGpuTransformerGemm::complete_retained_cohort_phase(
        p.selected_reader->stage_views, p.selected_reader->completion,
        p.queue_submission);
  if (p.decode_cohort) {
    // Move the member reference before locking. The final logical member can
    // own the last reference, so resetting it while holding the cohort's own
    // mutex would destroy both the mutex and retained Vulkan objects before
    // the lock guard releases them.
    auto cohort = std::move(p.decode_cohort);
    {
      std::lock_guard cohort_lock(cohort->mutex);
      if (!cohort->physical_submitted || !cohort->active_members)
        admitted_fault();
      if (!--cohort->active_members) {
        if (cohort->pending_members)
          admitted_fault();
        if (cohort->compiled && cohort->writes_candidate)
          cohort->candidate_write_dispatch.consume_after_completion();
        cohort->dispatch.consume_after_completion();
        cohort->physical_submitted = false;
      }
    }
  }
  if (p.cpu_authority) {
    if (p.output_transfer.execute() != PreparedVulkanTransferOutcome::Success)
      admitted_fault();
    auto transfer_completion = p.output_transfer.take_completion();
    transfer_completion.acknowledge();
    const auto &output = p.output_handle;
    const auto *output_values = reinterpret_cast<const float *>(
        output.storage()->host_ptr() + output.offset_bytes());
    const auto output_elements = output.desc().element_count;
    for (std::size_t index = 0; index < output_elements; ++index)
      if (!std::isfinite(output_values[index]))
        admitted_fault();
    PagedCachedAttentionAuthorityAccess::publish_candidate(*p.cpu_authority);
  }
  const SingleGpuPagedAttentionCompletion completion{
      p.request, p.identity.request_epoch, p.transaction, p.layer,
      p.identity.operation};
  auto route = p.route;
  p.state = PreparedSingleGpuPagedAttention::Impl::State::Completed;
  // Retire the old allocation before admitting the next operation against
  // the same authority or waking its completion route.
  completing = {};
  {
    std::lock_guard lock(mutex_);
    if (!completion_in_progress_ || prepared_.impl_)
      admitted_fault();
    completion_in_progress_ = false;
    completion_waited_ = false;
    snapshot_.prepared = false;
    snapshot_.submitted = false;
    const auto completed =
        checked::try_add(snapshot_.completed, std::uint64_t{1});
    if (!completed)
      admitted_fault();
    snapshot_.completed = completed.value();
  }
  route->deliver(completion);
}

void SingleGpuPagedAttentionAuthority::cancel_before_submission() noexcept {
  std::lock_guard lock(mutex_);
  if (!prepared_.impl_ ||
      prepared_.impl_->state !=
          PreparedSingleGpuPagedAttention::Impl::State::Prepared)
    admitted_fault();
  auto &p = *prepared_.impl_;
  for (auto &transfer : p.input_transfers)
    transfer.request_cancel();
  if (p.cpu_authority)
    p.output_transfer.request_cancel();
  for (auto &dispatch : p.dispatches)
    dispatch.cancel_before_submission();
  if (p.decode_cohort) {
    // Keep the cohort alive until after its mutex is released even when this
    // is the final logical member to cancel.
    auto cohort = std::move(p.decode_cohort);
    {
      std::lock_guard cohort_lock(cohort->mutex);
      if (cohort->physical_submitted || !cohort->active_members)
        admitted_fault();
      if (!--cohort->active_members) {
        if (cohort->compiled && cohort->writes_candidate)
          cohort->candidate_write_dispatch.cancel_before_submission();
        cohort->dispatch.cancel_before_submission();
      }
    }
  }
  p.state = PreparedSingleGpuPagedAttention::Impl::State::Cancelled;
  prepared_ = {};
  snapshot_.prepared = false;
  if (snapshot_.cancelled_before_submission ==
      std::numeric_limits<std::uint64_t>::max())
    admitted_fault();
  ++snapshot_.cancelled_before_submission;
}

SingleGpuPagedAttentionSnapshot
SingleGpuPagedAttentionAuthority::snapshot() const noexcept {
  std::lock_guard lock(mutex_);
  return snapshot_;
}

} // namespace vulformer

#endif
