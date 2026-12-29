#include "execution/vulkan_provider/vulkan_kv_candidate_write.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/vulkan_provider/single_gpu_transformer_unit.hpp"
#include "execution/vulkan_provider/vulkan_invocation_operands.hpp"
#include "shaders/kv_candidate_unary_1.spv.hpp"
#include "shaders/kv_candidate_unary_2.spv.hpp"
#include "shaders/kv_candidate_unary_3.spv.hpp"
#include "shaders/paged_kv_encode_block_arguments.spv.hpp"
#include "shaders/paged_kv_encode_block_fixed.spv.hpp"
#include "tensor_slice_lowering.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

// Fatal-path snapshot only: O(E) host storage/inspection for E retained source
// elements plus the canonical synchronous readback. This does not reconstruct
// the first bad producer or change ordinary completion/admission behavior.
void diagnose_candidate_source(const char *name, const TensorHandle &source) noexcept {
  try {
    const auto range = tensor_handle_to_vulkan_buffer_range(source);
    const auto &buffer = source.storage()->vulkan_buffer();
    auto storage = TensorStorage::make_host(
        Place::local_cpu(), TensorMemoryKind::HostPageable, source.desc().byte_size);
    buffer.download(storage->host_ptr(), source.desc().byte_size, range.offset_bytes);
    const auto binding = ModelExecutionTensorBinding::input(
        TensorHandle(source.desc(), std::move(storage)));
    std::size_t nonfinite = 0, first = source.desc().element_count;
    float maximum = 0;
    for (std::size_t index = 0; index < source.desc().element_count; ++index) {
      const auto value = load_cpu_activation(binding, index);
      if (!std::isfinite(value)) {
        if (!nonfinite) first = index;
        ++nonfinite;
      } else {
        maximum = std::max(maximum, std::abs(value));
      }
    }
    std::fprintf(stderr,
        "encoded GPU KV source snapshot: plane=%s runtime=%llu storage=%llu "
        "address=%llu offset_bytes=%zu bytes=%zu dtype=%u elements=%zu "
        "nonfinite=%zu first_nonfinite=%lld maximum_finite_abs=%g\n",
        name, static_cast<unsigned long long>(buffer.runtime()->runtime_identity()),
        static_cast<unsigned long long>(source.storage()->storage_identity()),
        static_cast<unsigned long long>(buffer.device_address()), range.offset_bytes,
        source.desc().byte_size, static_cast<unsigned>(source.desc().dtype),
        source.desc().element_count, nonfinite,
        nonfinite ? static_cast<long long>(first) : -1LL, double(maximum));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "encoded GPU KV source snapshot: plane=%s unavailable=%s\n",
                 name, error.what());
  }
}

// Validate byte coordinates before passing source and destination slices to Vulkan.
std::size_t multiply_bytes(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error("GPU KV candidate byte range overflows");
  return result.value();
}

std::size_t add_bytes(std::size_t left, std::size_t right) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error("GPU KV candidate byte range overflows");
  return result.value();
}

std::uint32_t shader_u32(std::size_t value) {
  const auto narrowed = checked::try_narrow<std::uint32_t>(value);
  if (!narrowed)
    throw std::length_error("encoded GPU KV candidate exceeds shader range");
  return narrowed.value();
}

PreparedSingleGpuFloat32Dispatch prepare_encoded_block_write(
    const TensorHandle &source, const VulkanDeviceBuffer &destination,
    const VulkanBufferSlice &status,
    std::size_t destination_offset, std::size_t destination_bytes,
    std::size_t plane_token_begin, std::size_t count, int head_count, int head_dim,
    std::optional<KvBlockFormat> format,
    const std::optional<VulkanBufferSlice> &arguments, std::uint32_t source_port,
    const std::optional<VulkanBufferSlice> &invocation_root) {
  const auto &buffer = source.storage()->vulkan_buffer();
  const auto runtime = buffer.runtime();
  const auto alignment = std::max<std::size_t>(
      1, runtime->capability_snapshot().min_storage_buffer_offset_alignment);
  const auto source_begin = add_bytes(
      source.storage()->vulkan_base_offset_bytes(), source.offset_bytes());
  const auto aligned_begin = source_begin - source_begin % alignment;
  const auto source_extent =
      add_bytes(source_begin - aligned_begin, source.desc().byte_size);
  if (source_begin % sizeof(float) != 0 || aligned_begin > buffer.size() ||
      source_extent > buffer.size() - aligned_begin ||
      !(buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) ||
      !(destination.usage() & vk::BufferUsageFlagBits::eStorageBuffer))
    throw std::invalid_argument("encoded GPU KV candidate buffer is invalid");
  const auto blocks_per_head = (static_cast<std::size_t>(head_dim) + 31) / 32;
  const auto blocks = multiply_bytes(
      multiply_bytes(count, static_cast<std::size_t>(head_count)),
      blocks_per_head);
  const std::array<std::uint32_t, 8> push{
      shader_u32(blocks),
      shader_u32((source_begin - aligned_begin) / sizeof(float)),
      0,
      shader_u32(plane_token_begin),
      shader_u32(static_cast<std::size_t>(head_count)),
      shader_u32(static_cast<std::size_t>(head_dim)),
      shader_u32(blocks_per_head),
      format ? static_cast<std::uint32_t>(*format) : 0u};
  VulkanBufferSlice input{buffer.place(), buffer, aligned_begin, source_extent,
                          source.storage()};
  VulkanBufferSlice output{destination.place(), destination,
                           destination_offset, destination_bytes};
  struct FixedPush {
    std::array<std::uint32_t, 8> base;
    std::array<vk::DeviceAddress, 3> addresses;
  } fixed_push{
      push,
      {input.buffer.device_address() + input.offset_bytes,
       output.buffer.device_address() + output.offset_bytes,
       status.buffer.device_address() + status.offset_bytes}};
  static_assert(sizeof(FixedPush) == 56);
  // The frame carries the current source, status and paired plane roots.
  if (arguments) {
    fixed_push.base[0] = 0;
    fixed_push.base[1] = source_port;
    fixed_push.base[3] = 0;
    fixed_push.addresses[1] = 0;
    fixed_push.addresses[0] =
        arguments->buffer.device_address() + arguments->offset_bytes;
    fixed_push.addresses[2] = 0;
  }
  std::vector<VulkanBufferSlice> retained_slices{input, output, status};
  if (arguments && !invocation_root)
    retained_slices.push_back(*arguments);
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {input};
  observation.outputs = {output, status};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_root) {
    if (!arguments)
      throw std::invalid_argument("candidate root requires an invocation frame");
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *arguments, {}, VulkanComputePipelineVariant::FixedInvocationActivationBegin,
        kPagedKvEncodeBlockArgumentsSpv, offsetof(FixedPush, addresses), invocation_root});
  }
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime,
       arguments ? std::span<const std::uint32_t>(kPagedKvEncodeBlockArgumentsSpv)
                 : std::span<const std::uint32_t>(kPagedKvEncodeBlockFixedSpv),
       std::move(retained_slices),
       std::as_bytes(std::span(&fixed_push, 1)),
       VulkanKernelId::PagedKvEncodeBlock,
       {shader_u32((blocks - 1) / 64 + 1), 1, 1},
       {},
       {},
       // Both ABIs now have zero descriptors and the same push size. Keep
       // their different shader bodies distinct in the pipeline cache.
       arguments ? VulkanComputePipelineVariant::FixedInvocationActivationBegin
                 : VulkanComputePipelineVariant::FixedDirectActivationBegin,
       std::move(observation)}, invocation ? &*invocation : nullptr);
}

// Keep reduced activation widening in the existing unary shader. Only its
// addressing differs: one plane spans the current contiguous candidate range,
// whose source/root/stride are published in the writer's existing frame.
PreparedSingleGpuFloat32Dispatch prepare_reduced_candidate_write(
    const TensorHandle &source, const VulkanBufferSlice &destination,
    const VulkanBufferSlice &arguments, std::size_t row_width,
    std::size_t token_count, std::uint32_t port,
    const VulkanActivationKernelBinding &activation,
    const std::optional<VulkanBufferSlice> &invocation_root) {
  const auto input = tensor_handle_to_vulkan_buffer_range(source);
  const auto elements = multiply_bytes(token_count, row_width);
  // Same layout as UnaryPushConstants; unused address fields carry immutable
  // candidate geometry, never a current physical page address.
  struct Push {
    std::uint32_t elements, port, width, operation;
    float scale;
    std::uint32_t unused_layout_width;
    vk::DeviceAddress frame;
    std::array<VulkanBufferInvocationAddress, 2> unused;
  } push{shader_u32(elements), port, shader_u32(row_width), 0, 1.0f,
         0,
         arguments.buffer.device_address() + arguments.offset_bytes,
         {VulkanBufferInvocationAddress{0, 0}, VulkanBufferInvocationAddress{0, 0}}};
  static_assert(sizeof(Push) == 48);
  std::span<const std::uint32_t> shader;
  switch (activation.input) {
  case VulkanActivationStorageImplementation::Float16Storage:
    shader = kKvCandidateUnary1Spv;
    break;
  case VulkanActivationStorageImplementation::BFloat16Float32Fallback:
    shader = kKvCandidateUnary2Spv;
    break;
  case VulkanActivationStorageImplementation::BFloat16Native:
    shader = kKvCandidateUnary3Spv;
    break;
  default:
    throw std::invalid_argument("reduced candidate conversion binding is invalid");
  }
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {input};
  observation.outputs = {destination};
  std::vector<VulkanBufferSlice> retained{input, destination};
  if (!invocation_root)
    retained.push_back(arguments);
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_root)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        arguments, {}, activation_pipeline_variant(activation), shader,
        offsetof(Push, frame), invocation_root});
  return detail::prepare_single_gpu_float32_internal_shader(
      {input.buffer.runtime(), shader, std::move(retained),
       std::as_bytes(std::span(&push, 1)), VulkanKernelId::Float32UnaryTransform,
       {shader_u32((elements - 1) / 256 + 1), 1, 1}, {}, {},
       activation_pipeline_variant(activation), std::move(observation)},
      invocation ? &*invocation : nullptr);
}

// The copy mechanism owns physical overlap and submission validation; this
// adapter binds model tensor authority to that mechanism's exact byte slices.
VulkanBufferSlice source_slice(const TensorHandle &tensor, std::size_t offset,
                               std::size_t size) {
  if (!tensor.is_valid() || !tensor.storage()->is_vulkan_storage() ||
      offset > tensor.desc().byte_size ||
      size > tensor.desc().byte_size - offset)
    throw std::invalid_argument("GPU KV candidate source range is invalid");
  const auto &buffer = tensor.storage()->vulkan_buffer();
  if (!(buffer.usage() & vk::BufferUsageFlagBits::eTransferSrc))
    throw std::invalid_argument("GPU KV candidate source cannot be copied");
  return {buffer.place(), buffer,
          add_bytes(tensor.storage()->vulkan_base_offset_bytes(),
                    add_bytes(tensor.offset_bytes(), offset)),
          size, tensor.storage()};
}

VulkanBufferSlice candidate_buffer_slice(const VulkanDeviceBuffer &buffer,
                             std::size_t offset, std::size_t size) {
  return {buffer.place(), buffer, offset, size};
}

bool same_physical_layer_binding(const RequestPagedKvConfig &logical,
                                 const RequestPagedKvConfig &physical,
                                 int layer) {
  return logical.request == physical.request &&
         logical.layer_count == physical.layer_count &&
         logical.tokens_per_page == physical.tokens_per_page &&
         logical.kv_head_count == physical.kv_head_count &&
         logical.key_head_dim == physical.key_head_dim &&
         logical.value_head_dim == physical.value_head_dim &&
         logical.block_format == physical.block_format &&
         logical.encoded_key_only == physical.encoded_key_only &&
         logical.layer_geometry == physical.layer_geometry &&
         logical.storage_layer(layer) == physical.storage_layer(layer) &&
         logical.residency_for_layer(layer) ==
             physical.residency_for_layer(layer) &&
         logical.backing_for_layer(layer) == physical.backing_for_layer(layer);
}

} // namespace

struct PreparedVulkanKvCandidateWrite::Impl {
  RequestPagedKvLayerAuthorization authorization;
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  TensorHandle keys;
  TensorHandle values;
  std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> plane_leases;
  PreparedSingleGpuFloat32CopyBatch copies;
  // Fragmented typed candidates widen directly into their exact page ranges
  // through the common unary storage converter, under the attention fence.
  std::vector<PreparedSingleGpuFloat32Dispatch> conversions;
  std::vector<vk::CommandBuffer> retained_conversion_compute;
  std::size_t converted_bytes = 0;
  bool encoded = false;
  VulkanBufferSlice encoded_status;
  TensorHandle compiled_status_parameters;
  std::size_t compiled_status_offset_bytes = 0;
  std::vector<PreparedSingleGpuFloat32Dispatch *> conversion_refs;
  std::vector<vk::CommandBuffer> conversion_commands;
  bool shared_alias = false;
  bool compiled_attention_write = false;
  bool submitted = false;
  bool replayed_command = false;
  bool copy_completed = false;
  VulkanQueueSubmissionIdentity compute_submission;
};

PreparedVulkanKvCandidateWrite::PreparedVulkanKvCandidateWrite() noexcept =
    default;
PreparedVulkanKvCandidateWrite::PreparedVulkanKvCandidateWrite(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedVulkanKvCandidateWrite::PreparedVulkanKvCandidateWrite(
    PreparedVulkanKvCandidateWrite &&) noexcept = default;
PreparedVulkanKvCandidateWrite &PreparedVulkanKvCandidateWrite::operator=(
    PreparedVulkanKvCandidateWrite &&other) noexcept {
  if (impl_)
    process_fatal_invariant("GPU KV candidate write move assignment");
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedVulkanKvCandidateWrite::~PreparedVulkanKvCandidateWrite() {
  if (impl_ && impl_->submitted)
    process_fatal_invariant("submitted GPU KV candidate write was dropped");
}

PreparedVulkanKvCandidateWrite PreparedVulkanKvCandidateWrite::prepare(
    RequestPagedKvLayerAuthorization authorization,
    std::shared_ptr<VulkanKvRequestReservation> reservation, TensorHandle keys,
    TensorHandle values, bool evaluation_owned_fence,
    bool compiler_owned_dispatch,
    std::optional<VulkanBufferSlice> invocation_arguments,
    std::optional<VulkanBufferSlice> invocation_root) {
  if (authorization.reads_prefix_only())
    throw std::invalid_argument("read-only canvas has no KV writer grant");
  if (!authorization.live_for_preparation() || !reservation ||
      !keys.is_valid() || !values.is_valid())
    throw std::invalid_argument("GPU KV candidate authority is incomplete");
  const auto &config = authorization.config();
  const int layer = authorization.layer();
  if (!authorization.binds_reservation(*reservation) ||
      !same_physical_layer_binding(config, reservation->config(), layer) ||
      config.residency_for_layer(layer) != KvPageResidencyTier::Gpu ||
      config.backing_for_layer(layer) != KvPageBackingKind::GpuMemory ||
      config.storage_layer(layer) != layer)
    throw std::invalid_argument("GPU KV candidate physical layer mismatch");
  const auto &geometry = config.layer(layer);
  const auto dtype = keys.desc().dtype;
  const bool reduced = dtype != TensorDType::Float32;
  const bool encoded = config.block_format.has_value();
  // Compiled writers load reduced sources directly. The standalone encoded
  // writer still consumes Float32 and must not be built for reduced storage.
  if (encoded && reduced && !compiler_owned_dispatch)
    throw std::invalid_argument(
        "encoded GPU KV candidate requires direct Float32 block writing");
  if (dtype != TensorDType::Float32 && dtype != TensorDType::Float16 &&
      dtype != TensorDType::BFloat16)
    throw std::invalid_argument("GPU KV candidate source dtype is unsupported");
  const int token_count =
      authorization.candidate_end() - authorization.candidate_begin();
  if (token_count <= 0 ||
      keys.desc() != TensorDesc(dtype, {token_count, geometry.kv_head_count,
                                        geometry.key_head_dim}) ||
      values.desc() != TensorDesc(dtype, {token_count, geometry.kv_head_count,
                                          geometry.value_head_dim}) ||
      !keys.storage()->is_vulkan_storage() ||
      !values.storage()->is_vulkan_storage())
    throw std::invalid_argument("GPU KV candidate tensor geometry mismatch");
  const auto &key_buffer = keys.storage()->vulkan_buffer();
  const auto &value_buffer = values.storage()->vulkan_buffer();
  if (key_buffer.runtime() != value_buffer.runtime())
    throw std::invalid_argument("GPU KV candidate source runtime mismatch");
  // Reduced sources use a storage-buffer shader. Validate their physical
  // addressing before retaining the destination planes.
  if (reduced &&
      (keys.offset_bytes() % tensor_dtype_size(dtype) != 0 ||
       values.offset_bytes() % tensor_dtype_size(dtype) != 0 ||
       !(key_buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) ||
       !(value_buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer)))
    throw std::invalid_argument("GPU KV candidate typed source is invalid");

  const std::size_t key_row = multiply_bytes(
      static_cast<std::size_t>(geometry.key_row_width()), sizeof(float));
  const std::size_t value_row = multiply_bytes(
      static_cast<std::size_t>(geometry.value_row_width()), sizeof(float));
  const auto encoded_key_row =
      encoded ? kv_page_byte_layout(1, geometry.kv_head_count,
                                    geometry.key_head_dim, 0,
                                    config.block_format, 1)
                    .payload_bytes
              : key_row;
  const auto encoded_value_row =
      encoded ? kv_page_byte_layout(1, geometry.kv_head_count,
                                    geometry.value_head_dim, 0,
                                    config.value_block_format(), 1)
                    .payload_bytes
              : value_row;
  const int candidate_begin = authorization.candidate_begin();
  const int candidate_end = authorization.candidate_end();
  if (candidate_begin < 0 || candidate_end > reservation->request_token_capacity(config.request))
    throw std::invalid_argument("GPU KV candidate exceeds its owner capacity");
  // The frame needs word-aligned roots for encoded rows. Visibility still
  // starts at the actual candidate token, including within an allocation unit.
  const int unit_tokens = config.tokens_per_page;
  const int first_token = candidate_begin / unit_tokens * unit_tokens;
  const int end_token = ((candidate_end - 1) / unit_tokens + 1) * unit_tokens;
  auto planes = reservation->bind_contiguous_tokens(layer, first_token, end_token);
  if (!planes || planes->keys.buffer.runtime() != key_buffer.runtime() ||
      planes->values.buffer.runtime() != key_buffer.runtime())
    throw std::invalid_argument("GPU KV candidate requires a contiguous plane pair on its runtime");
  const auto overlaps_storage = [](const TensorHandle &source,
                                   const VulkanBufferSlice &destination) {
    const auto input = tensor_handle_to_vulkan_buffer_range(source);
    if (input.buffer.storage_identity() != destination.buffer.storage_identity())
      return false;
    const auto first = bytes::try_size_byte_range(input.offset_bytes, input.size_bytes);
    const auto second = bytes::try_size_byte_range(destination.offset_bytes, destination.size_bytes);
    if (!first || !second)
      throw std::overflow_error("GPU KV candidate alias range overflows");
    return bytes::ranges_overlap(first.value(), second.value());
  };
  for (const auto *source : {&keys, &values})
    for (const auto *plane : {&planes->keys, &planes->values})
      if (overlaps_storage(*source, *plane))
        throw std::invalid_argument("GPU KV candidate source aliases its persistent planes");

  auto impl = std::make_unique<Impl>();
  impl->encoded = encoded;
  if (encoded) {
    impl->encoded_status = reservation->encoded_candidate_status(layer);
    const std::uint32_t clear = 0;
    std::memcpy(impl->encoded_status.buffer.persistent_mapped_data() +
                    impl->encoded_status.offset_bytes,
                &clear, sizeof(clear));
  }
  if (invocation_arguments && (encoded || reduced)) {
    validate_invocation_argument_bank(*invocation_arguments,
                                      key_buffer.runtime(), 8);
    const std::array roots{
        tensor_handle_to_vulkan_buffer_range(keys),
        tensor_handle_to_vulkan_buffer_range(values),
        encoded ? impl->encoded_status : *invocation_arguments,
        planes->keys, planes->values};
    write_invocation_device_addresses(*invocation_arguments, roots);
    const std::array extent{
        shader_u32(candidate_begin), shader_u32(candidate_end),
        shader_u32(first_token)};
    std::memcpy(invocation_arguments->buffer.persistent_mapped_data() +
                    invocation_arguments->offset_bytes + roots.size() * sizeof(vk::DeviceAddress),
                extent.data(), sizeof(extent));
  }

  const auto rows = static_cast<std::size_t>(token_count);
  const auto skipped = static_cast<std::size_t>(candidate_begin - first_token);
  const auto candidate_slice = [&](const VulkanBufferSlice &plane, std::size_t row_bytes) {
    return candidate_buffer_slice(plane.buffer, add_bytes(plane.offset_bytes, multiply_bytes(skipped, row_bytes)),
                      multiply_bytes(rows, row_bytes));
  };
  if (!encoded && !reduced) {
    const std::array copies{
        SingleGpuFloat32DeviceCopy{source_slice(keys, 0, multiply_bytes(rows, key_row)),
                                   candidate_slice(planes->keys, key_row)},
        SingleGpuFloat32DeviceCopy{source_slice(values, 0, multiply_bytes(rows, value_row)),
                                   candidate_slice(planes->values, value_row)}};
    impl->copies = prepare_single_gpu_float32_copy_batch(copies, evaluation_owned_fence);
  } else if (encoded && !reduced) {
    const auto encode = [&](const TensorHandle &source, const VulkanBufferSlice &plane,
                            int width, std::optional<KvBlockFormat> format,
                            std::uint32_t port) {
      return prepare_encoded_block_write(source, plane.buffer, impl->encoded_status,
          plane.offset_bytes, plane.size_bytes, skipped, rows,
          geometry.kv_head_count, width, format, invocation_arguments,
          port, invocation_root);
    };
    impl->conversions.push_back(encode(keys, planes->keys, geometry.key_head_dim,
                                      config.block_format, 0));
    impl->conversions.push_back(encode(values, planes->values, geometry.value_head_dim,
                                      config.value_block_format(), 1));
  } else if (!compiler_owned_dispatch) {
    const auto input = select_vulkan_activation_storage(
        activation_storage_mode_from_dtype(dtype), ComputationMode::Performance,
        key_buffer.runtime()->capability_snapshot());
    const auto binding =
        vulkan_activation_kernel_binding(input, VulkanActivationStorageSelection{});
    const auto convert = [&](const TensorHandle &source, const VulkanBufferSlice &plane,
                             std::size_t row_bytes, std::uint32_t port) {
      if (invocation_arguments)
        return prepare_reduced_candidate_write(source, plane, *invocation_arguments,
            row_bytes / sizeof(float), rows, port, binding, invocation_root);
      SingleGpuFloat32UnarySpec spec;
      spec.input = tensor_handle_to_vulkan_buffer_range(source);
      spec.output = candidate_slice(plane, row_bytes);
      spec.element_count = spec.output.size_bytes / sizeof(float);
      spec.parameter = 1.0f;
      spec.activation = binding;
      spec.defer_initial_command_recording = true;
      return prepare_single_gpu_float32_unary(spec);
    };
    impl->conversions.push_back(convert(keys, planes->keys, key_row, 0));
    impl->conversions.push_back(convert(values, planes->values, value_row, 1));
  }
  if (encoded || (reduced && !compiler_owned_dispatch))
    impl->converted_bytes = multiply_bytes(rows, add_bytes(encoded_key_row, encoded_value_row));
  for (auto &conversion : impl->conversions)
    impl->conversion_refs.push_back(&conversion);
  impl->conversion_commands.reserve(impl->conversions.size());
  impl->authorization = std::move(authorization);
  impl->reservation = std::move(reservation);
  impl->keys = std::move(keys);
  impl->values = std::move(values);
  impl->plane_leases = std::move(planes->leases);
  return PreparedVulkanKvCandidateWrite(std::move(impl));
}

PreparedVulkanKvCandidateWrite
PreparedVulkanKvCandidateWrite::prepare_shared_alias(
    RequestPagedKvLayerAuthorization authorization,
    std::shared_ptr<VulkanKvRequestReservation> reservation) {
  if (!authorization.live_for_preparation() || !reservation ||
      !authorization.binds_reservation(*reservation) ||
      !same_physical_layer_binding(authorization.config(),
                                   reservation->config(),
                                   authorization.layer()) ||
      authorization.config().residency_for_layer(authorization.layer()) !=
          KvPageResidencyTier::Gpu ||
      authorization.config().backing_for_layer(authorization.layer()) !=
          KvPageBackingKind::GpuMemory ||
      authorization.config().storage_layer(authorization.layer()) ==
          authorization.layer())
    throw std::invalid_argument("GPU KV shared alias authority is invalid");
  auto impl = std::make_unique<Impl>();
  impl->authorization = std::move(authorization);
  impl->reservation = std::move(reservation);
  impl->shared_alias = true;
  return PreparedVulkanKvCandidateWrite(std::move(impl));
}

PreparedVulkanKvCandidateWrite::operator bool() const noexcept {
  return static_cast<bool>(impl_);
}
std::size_t PreparedVulkanKvCandidateWrite::copy_count() const noexcept {
  return impl_ ? impl_->copies.copy_count() + impl_->conversions.size() : 0;
}
std::size_t PreparedVulkanKvCandidateWrite::copy_bytes() const noexcept {
  return impl_ ? impl_->copies.copy_bytes() + impl_->converted_bytes : 0;
}
void PreparedVulkanKvCandidateWrite::submit() noexcept {
  if (!impl_ || !impl_->authorization.active() || impl_->submitted)
    process_fatal_invariant("GPU KV candidate write is not active");
  if (!impl_->conversions.empty())
    impl_->compute_submission = PreparedSingleGpuFloat32Dispatch::submit_batch(
        impl_->conversion_refs, impl_->conversion_commands);
  else if (!impl_->shared_alias)
    impl_->copies.submit();
  impl_->submitted = true;
}
bool PreparedVulkanKvCandidateWrite::ready_for_attention_composition(
    const std::shared_ptr<VulkanRuntime> &runtime) const noexcept {
  if (!impl_ || impl_->submitted || !impl_->authorization.active())
    return false;
  if (impl_->shared_alias)
    return impl_->reservation->runtime() == runtime;
  if (!impl_->conversions.empty())
    return std::all_of(impl_->conversions.begin(), impl_->conversions.end(),
                       [&](const auto &conversion) {
                         return conversion.ready_for_composed_batch(runtime);
                       });
  return impl_->copies.ready_for_composed_batch(runtime);
}
bool PreparedVulkanKvCandidateWrite::matches_attention_composition(
    RequestId request, std::uint64_t transaction, int layer) const noexcept {
  return impl_ && impl_->authorization.request() == request &&
         impl_->authorization.transaction() == transaction &&
         impl_->authorization.layer() == layer;
}
std::size_t
PreparedVulkanKvCandidateWrite::composition_command_count() const noexcept {
  return !impl_ || impl_->shared_alias || impl_->compiled_attention_write ? 0
         : impl_->conversions.empty()  ? 1
                                       : impl_->conversions.size();
}
void PreparedVulkanKvCandidateWrite::append_attention_composition_commands(
    std::vector<vk::CommandBuffer> &commands) const noexcept {
  if (!impl_ || impl_->submitted ||
      commands.capacity() - commands.size() < composition_command_count())
    process_fatal_invariant("GPU KV candidate attention composition");
  if (impl_->shared_alias || impl_->compiled_attention_write)
    return;
  if (!impl_->conversions.empty()) {
    for (auto &conversion : impl_->conversions)
      commands.push_back(conversion.command_for_composed_batch());
  } else
    commands.push_back(impl_->copies.command_for_composed_batch());
}
std::size_t PreparedVulkanKvCandidateWrite::prepare_retained_compute(
    std::vector<VulkanRetainedComputeCommand> &commands,
    SingleGpuRetainedCommandCache *cache, std::size_t operation_offset) {
  if (!impl_ || impl_->submitted || !impl_->retained_conversion_compute.empty())
    throw std::logic_error("KV writer retained compute is not preparable");
  if (impl_->shared_alias || impl_->compiled_attention_write)
    return 0;
  std::vector<std::pair<PreparedSingleGpuFloat32Dispatch *,
                        PreparedQuantizedVulkanGemm *>> operations;
  operations.reserve(impl_->conversions.size());
  for (auto &conversion : impl_->conversions)
    operations.emplace_back(&conversion, nullptr);
  std::vector<VulkanRetainedComputeCommand> selected;
  impl_->retained_conversion_compute =
      PreparedSingleGpuTransformerGemm::prepare_retained_compute_secondaries(
          operations, impl_->reservation->runtime(), selected, {}, cache,
          operation_offset);
  commands.insert(commands.end(), std::make_move_iterator(selected.begin()),
                  std::make_move_iterator(selected.end()));
  return operations.size();
}

void PreparedVulkanKvCandidateWrite::replay_into_attention_composition(
    vk::CommandBuffer command) noexcept {
  if (!impl_ || impl_->compiled_attention_write || impl_->submitted)
    process_fatal_invariant("GPU KV candidate replay composition");
  if (impl_->shared_alias)
    return;
  if (!impl_->retained_conversion_compute.empty()) {
    if (impl_->retained_conversion_compute.size() != impl_->conversions.size())
      process_fatal_invariant("GPU KV retained writer compute inventory");
    for (std::size_t i = 0; i < impl_->conversions.size(); ++i)
      impl_->conversions[i].record_retained_compute_call(
          command, impl_->retained_conversion_compute[i]);
  } else if (!impl_->conversions.empty()) {
    for (auto &conversion : impl_->conversions)
      conversion.replay_into_composed_command(command);
  } else
    impl_->copies.replay_into_composed_command(command);
}
void PreparedVulkanKvCandidateWrite::
    mark_attention_composition_pending() noexcept {
  if (!impl_ || impl_->submitted || !impl_->authorization.active())
    process_fatal_invariant("GPU KV candidate composition pending");
  if (!impl_->conversions.empty()) {
    for (auto &conversion : impl_->conversions)
      conversion.mark_composed_batch_command_pending();
  } else if (!impl_->shared_alias && !impl_->compiled_attention_write)
    impl_->copies.mark_composed_batch_command_pending();
}
void PreparedVulkanKvCandidateWrite::mark_attention_composition_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->submitted || !impl_->authorization.active())
    process_fatal_invariant("GPU KV candidate composition submission");
  if (!impl_->conversions.empty()) {
    impl_->compute_submission = submission;
    for (auto &conversion : impl_->conversions)
      conversion.mark_composed_batch_submitted(submission);
  } else if (impl_->shared_alias || impl_->compiled_attention_write)
    impl_->compute_submission = submission;
  else
    impl_->copies.mark_composed_batch_submitted(submission);
  impl_->submitted = true;
}
void PreparedVulkanKvCandidateWrite::
    mark_replayed_attention_composition_submitted(
        const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->submitted || !impl_->authorization.active())
    process_fatal_invariant("GPU KV candidate replay submission");
  if (!impl_->conversions.empty()) {
    impl_->compute_submission = submission;
    for (auto &conversion : impl_->conversions)
      conversion.mark_secondary_composed_batch_submitted(submission);
  } else if (impl_->shared_alias || impl_->compiled_attention_write)
    impl_->compute_submission = submission;
  else
    impl_->copies.mark_replayed_composed_batch_submitted(submission);
  impl_->replayed_command = true;
  impl_->submitted = true;
}
VulkanKvCandidateQueuePredecessor
PreparedVulkanKvCandidateWrite::queue_predecessor() const noexcept {
  if (!impl_ || !impl_->submitted || impl_->shared_alias ||
      (!impl_->copies && impl_->conversions.empty()))
    process_fatal_invariant("GPU KV candidate queue predecessor");
  const auto runtime = impl_->keys.storage()->vulkan_buffer().runtime();
  if (!runtime)
    process_fatal_invariant("GPU KV candidate queue runtime");
  return {impl_->authorization.request(), impl_->authorization.transaction(),
          impl_->authorization.layer(), runtime->runtime_identity(),
          runtime->physical_device_identity()};
}
void PreparedVulkanKvCandidateWrite::complete_and_publish() noexcept {
  complete_copy();
  publish_completed();
}
void PreparedVulkanKvCandidateWrite::complete_copy() noexcept {
  if (!impl_ || !impl_->submitted || !impl_->authorization.active())
    process_fatal_invariant("GPU KV candidate write completion is invalid");
  if (impl_->copy_completed)
    process_fatal_invariant("GPU KV candidate copy completed twice");
  if (!impl_->conversions.empty())
    PreparedSingleGpuFloat32Dispatch::complete_batch(impl_->conversion_refs);
  else if (!impl_->shared_alias)
    impl_->copies.complete();
  impl_->copy_completed = true;
}
void PreparedVulkanKvCandidateWrite::complete_copy_covered(
    const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  if (!impl_ || !impl_->submitted || !impl_->authorization.active() ||
      impl_->copy_completed)
    process_fatal_invariant("GPU KV covered candidate completion is invalid");
  if (impl_->compiled_attention_write || impl_->shared_alias ||
      !impl_->conversions.empty()) {
    if (!covering_completion.covers(impl_->compute_submission))
      process_fatal_invariant("GPU KV candidate completion is not covered");
    for (auto &conversion : impl_->conversions) {
      if (impl_->replayed_command)
        conversion.complete_secondary_composed_batch_without_wait();
      else
        conversion.complete_composed_batch_without_wait();
    }
  } else if (impl_->replayed_command)
    impl_->copies.complete_replayed_covered(covering_completion);
  else
    impl_->copies.complete_covered(covering_completion);
  impl_->copy_completed = true;
}

bool PreparedVulkanKvCandidateWrite::ready_for_compiled_attention_write(
    const std::shared_ptr<VulkanRuntime> &runtime) const noexcept {
  return impl_ && !impl_->shared_alias &&
         !impl_->compiled_attention_write &&
         !impl_->submitted && impl_->authorization.active() && runtime &&
         impl_->keys.storage()->vulkan_buffer().runtime() == runtime &&
         impl_->values.storage()->vulkan_buffer().runtime() == runtime;
}

bool PreparedVulkanKvCandidateWrite::is_shared_alias() const noexcept {
  return impl_ && impl_->shared_alias;
}

const TensorHandle &
PreparedVulkanKvCandidateWrite::compiled_key_source() const noexcept {
  if (!impl_)
    process_fatal_invariant("GPU KV compiled key source is missing");
  return impl_->keys;
}

const TensorHandle &
PreparedVulkanKvCandidateWrite::compiled_value_source() const noexcept {
  if (!impl_)
    process_fatal_invariant("GPU KV compiled value source is missing");
  return impl_->values;
}

void PreparedVulkanKvCandidateWrite::adopt_compiled_attention_write(
    const TensorHandle *parameters, std::size_t status_word_offset) noexcept {
  if (!impl_ || impl_->compiled_attention_write || impl_->submitted ||
      !impl_->authorization.active())
    process_fatal_invariant("GPU KV compiled candidate adoption is invalid");
  if (impl_->encoded) {
    if (!parameters || !parameters->is_valid() ||
        !parameters->storage()->is_vulkan_storage() ||
        !parameters->storage()->vulkan_mapped_data() ||
        parameters->desc().element_count <= status_word_offset)
      process_fatal_invariant("encoded compiled status backing is invalid");
    impl_->compiled_status_parameters = *parameters;
    impl_->compiled_status_offset_bytes =
        parameters->offset_bytes() + status_word_offset * sizeof(std::uint32_t);
    impl_->conversions.clear();
    impl_->converted_bytes = 0;
  }
  if (!impl_->encoded && !impl_->shared_alias &&
      impl_->keys.desc().dtype == TensorDType::Float32)
    impl_->copies.discard();
  impl_->compiled_attention_write = true;
}

bool PreparedVulkanKvCandidateWrite::uses_compiled_attention_write()
    const noexcept {
  return impl_ && impl_->compiled_attention_write;
}
bool PreparedVulkanKvCandidateWrite::encoded_source_finite() const noexcept {
  if (!impl_ || !impl_->copy_completed || !impl_->encoded)
    process_fatal_invariant("encoded GPU KV source validation is not settled");
  std::uint32_t nonfinite = 0;
  if (impl_->compiled_attention_write)
    std::memcpy(&nonfinite,
                impl_->compiled_status_parameters.storage()->vulkan_mapped_data() +
                    impl_->compiled_status_offset_bytes,
                sizeof(nonfinite));
  else
    std::memcpy(&nonfinite,
                impl_->encoded_status.buffer.persistent_mapped_data() +
                    impl_->encoded_status.offset_bytes,
                sizeof(nonfinite));
  return nonfinite == 0;
}
void PreparedVulkanKvCandidateWrite::publish_completed() noexcept {
  if (!impl_ || !impl_->copy_completed || !impl_->authorization.active())
    process_fatal_invariant("GPU KV candidate publication is invalid");
  if (impl_->encoded && !encoded_source_finite()) {
    std::uint32_t nonfinite_flags = 0;
    if (impl_->compiled_attention_write)
      std::memcpy(&nonfinite_flags,
                  impl_->compiled_status_parameters.storage()->vulkan_mapped_data() +
                      impl_->compiled_status_offset_bytes,
                  sizeof(nonfinite_flags));
    else
      std::memcpy(&nonfinite_flags,
                  impl_->encoded_status.buffer.persistent_mapped_data() +
                      impl_->encoded_status.offset_bytes,
                  sizeof(nonfinite_flags));
    std::fprintf(stderr,
                 "encoded GPU KV nonfinite source: request=%llu layer=%d "
                 "transaction=%llu compiled_write=%d copies=%zu flags=%u\n",
                 static_cast<unsigned long long>(
                     impl_->authorization.request().value),
                 impl_->authorization.layer(),
                 static_cast<unsigned long long>(
                     impl_->authorization.transaction()),
                 static_cast<int>(impl_->compiled_attention_write),
                 impl_->copies.copy_count(), nonfinite_flags);
    if (impl_->compiled_attention_write) {
      const auto &storage = *impl_->compiled_status_parameters.storage();
      std::fprintf(stderr,
          "encoded GPU KV status view: storage=%llu storage_base_bytes=%zu "
          "status_offset_bytes=%zu candidate_begin=%d candidate_end=%d\n",
          static_cast<unsigned long long>(storage.storage_identity()),
          storage.vulkan_base_offset_bytes(), impl_->compiled_status_offset_bytes,
          impl_->authorization.candidate_begin(), impl_->authorization.candidate_end());
    }
    diagnose_candidate_source("key", impl_->keys);
    diagnose_candidate_source("value", impl_->values);
    process_fatal_invariant("encoded GPU KV candidate contains nonfinite input");
  }
  impl_->authorization.publish_device_prevalidated();
  impl_.reset();
}
void PreparedVulkanKvCandidateWrite::execute_and_publish() noexcept {
  submit();
  complete_and_publish();
}
void PreparedVulkanKvCandidateWrite::complete_without_publication() noexcept {
  complete_copy();
  discard_completed();
}
void PreparedVulkanKvCandidateWrite::discard_completed() noexcept {
  if (!impl_ || !impl_->copy_completed || !impl_->authorization.active())
    process_fatal_invariant("GPU KV candidate cancellation is invalid");
  impl_.reset();
}
void PreparedVulkanKvCandidateWrite::discard() noexcept {
  if (impl_ && impl_->submitted)
    process_fatal_invariant("submitted GPU KV candidate write was discarded");
  impl_.reset();
}

} // namespace vulformer

#endif
