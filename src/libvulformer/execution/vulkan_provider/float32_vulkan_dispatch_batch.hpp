#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "model_utils.hpp"
#include "shaders/float32_affine_normalization.spv.hpp"
#include "shaders/float32_bidirectional_attention.spv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer::float32_vulkan {

using Dispatch = PreparedSingleGpuFloat32Dispatch;
using Runtime = std::shared_ptr<VulkanRuntime>;

constexpr std::size_t kFrameBytes =
    5 * VulkanInvocationFrameLayout::operand_bytes;

inline std::uint32_t shader_dimension(std::size_t value) {
  const auto dimension = checked::try_narrow<std::uint32_t>(value);
  if (!dimension || value == 0)
    throw std::invalid_argument(
        "Float32 tensor extent exceeds Vulkan shader indexing");
  return dimension.value();
}

inline TensorHandle device_tensor(const Runtime &runtime,
                                  const TensorDesc &desc) {
  constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                         vk::BufferUsageFlagBits::eTransferSrc |
                         vk::BufferUsageFlagBits::eTransferDst;
  (void)shader_dimension(desc.element_count);
  auto storage = TensorStorage::make_vulkan(
      runtime->place(), TensorMemoryKind::GpuDeviceLocal,
      runtime->create_buffer(desc.byte_size, usage,
                             vk::MemoryPropertyFlagBits::eDeviceLocal));
  return TensorHandle(desc, std::move(storage), 0, desc.byte_size);
}

inline VulkanBufferSlice slice(const TensorHandle &tensor) {
  const auto &storage = tensor.storage();
  return {
      tensor.place(), storage->vulkan_buffer(),
      checked_add(storage->vulkan_base_offset_bytes(), tensor.offset_bytes()),
      tensor.desc().byte_size, storage};
}

inline TensorHandle upload(const Runtime &runtime, const TensorHandle &host,
                           const TensorDesc &desc) {
  if (host.desc() != desc || !host.storage() ||
      !host.storage()->is_host_storage())
    throw std::invalid_argument("Expected a shaped Float32 host tensor");
  auto device = device_tensor(runtime, desc);
  const auto buffer = slice(device);
  buffer.buffer.upload(std::as_const(*host.storage()).host_ptr() +
                           host.offset_bytes(),
                       desc.byte_size, buffer.offset_bytes);
  return device;
}

struct NormPush {
  std::uint32_t width, pixels_per_channel;
  std::uint32_t reserved;
  std::uint32_t affine_channels;
  std::uint64_t argument_address = 0;
};
static_assert(sizeof(NormPush) == 24);

struct AttentionPush {
  std::uint32_t rows, width, head_width;
  std::uint32_t reserved;
  std::uint64_t argument_address = 0;
};
static_assert(sizeof(AttentionPush) == 24);

// Records an ordered, device-local Float32 sequence and settles exactly the
// submitted commands under a single covering fence.
class DispatchBatch {
public:
  DispatchBatch(Runtime runtime, std::size_t dispatch_count)
      : runtime(std::move(runtime)),
        frame_stride(
            checked::try_align_up(
                kFrameBytes, std::max<std::size_t>(
                                 1, this->runtime->capability_snapshot()
                                        .min_storage_buffer_offset_alignment))
                .value()),
        frames(this->runtime->create_buffer(
            checked_mul(dispatch_count, frame_stride),
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            false, VulkanBufferMappingMode::Persistent)) {
    dispatches.reserve(dispatch_count);
    ordered.reserve(dispatch_count);
    scratch.reserve(dispatch_count);
  }

  void set_unit(ModelExecutionUnitIdentity identity) {
    correlation.unit = identity;
    correlation.request_identity = identity.request_id.raw_id();
  }

  void normalize(VulkanBufferSlice input, VulkanBufferSlice weight,
                 VulkanBufferSlice bias, VulkanBufferSlice output,
                 std::size_t groups, std::size_t group_width,
                 std::size_t pixels_per_channel, std::size_t affine_channels,
                 float epsilon, VulkanKernelId identity) {
    const std::array operands{input, weight, bias, output};
    const std::array parameters{std::bit_cast<std::uint32_t>(epsilon)};
    shader(NormPush{shader_dimension(group_width),
                    shader_dimension(pixels_per_channel), 0,
                    shader_dimension(affine_channels)},
           k_float32_affine_normalization_spv, identity,
           {shader_dimension(groups), 1, 1}, operands, parameters);
  }

  void normalize(const TensorHandle &input, const TensorHandle &weight,
                 const TensorHandle &bias, const TensorHandle &output,
                 float epsilon) {
    const auto &shape = input.desc().shape;
    normalize(slice(input), slice(weight), slice(bias), slice(output), shape[0],
              shape[1], 1, shape[1], epsilon, VulkanKernelId::Float32LayerNorm);
  }

  void project(VulkanBufferSlice input, VulkanBufferSlice weight,
               std::optional<VulkanBufferSlice> bias, VulkanBufferSlice output,
               std::size_t rows, std::size_t input_width,
               std::size_t output_width,
               VulkanActivationKernelBinding activation = {}) {
    SingleGpuFloat32GemmSpec spec;
    spec.input = std::move(input);
    spec.output = std::move(output);
    spec.weight = std::move(weight);
    spec.bias = std::move(bias);
    spec.packed_rows = rows;
    spec.k = input_width;
    spec.n = spec.n_end = output_width;
    spec.activation = activation;
    spec.correlation = correlation;
    const auto bank = next_frame();
    dispatches.push_back(prepare_single_gpu_float32_gemm(spec, &bank));
  }

  void project(const TensorHandle &input, const TensorHandle &weight,
               const TensorHandle *bias, const TensorHandle &output,
               VulkanActivationKernelBinding activation = {}) {
    project(slice(input), slice(weight),
            bias ? std::optional(slice(*bias)) : std::nullopt, slice(output),
            input.desc().shape[0], input.desc().shape[1],
            output.desc().shape[1], activation);
  }

  void add(VulkanBufferSlice lhs, VulkanBufferSlice rhs,
           VulkanBufferSlice output, std::size_t rows, std::size_t width) {
    SingleGpuFloat32ResidualAddSpec spec;
    spec.lhs = std::move(lhs);
    spec.rhs = std::move(rhs);
    spec.output = std::move(output);
    spec.packed_rows = rows;
    spec.width = width;
    spec.correlation = correlation;
    const auto bank = next_frame();
    dispatches.push_back(prepare_single_gpu_float32_residual_add(spec, &bank));
  }

  void add(const TensorHandle &lhs, const TensorHandle &rhs,
           const TensorHandle &output) {
    add(slice(lhs), slice(rhs), slice(output), output.desc().shape[0],
        output.desc().shape[1]);
  }

  void activate(VulkanBufferSlice input, VulkanBufferSlice output,
                std::size_t elements, SingleGpuFloat32UnaryKind kind) {
    SingleGpuFloat32UnarySpec spec;
    spec.input = std::move(input);
    spec.output = std::move(output);
    spec.element_count = elements;
    spec.kind = kind;
    spec.correlation = correlation;
    const auto bank = next_frame();
    append(prepare_single_gpu_float32_unary(spec, &bank));
  }

  void attend(const std::array<VulkanBufferSlice, 4> &operands,
              std::size_t rows, std::size_t width, std::size_t heads) {
    if (heads == 0 || width % heads)
      throw std::invalid_argument("Invalid Float32 Vulkan attention heads");
    const auto head_width = shader_dimension(width / heads);
    const std::array parameters{std::bit_cast<std::uint32_t>(
        1.0f / std::sqrt(static_cast<float>(head_width)))};
    shader(AttentionPush{shader_dimension(rows), shader_dimension(width),
                         head_width, 0},
           k_float32_bidirectional_attention_spv,
           VulkanKernelId::Float32BidirectionalAttention,
           {shader_dimension(rows), shader_dimension(heads), 1}, operands,
           parameters);
  }

  void submit() noexcept {
    for (auto &dispatch : dispatches)
      ordered.push_back(&dispatch);
    Dispatch::submit_batch(ordered, scratch);
  }

  void complete() noexcept {
    Dispatch::complete_batch(ordered);
    ordered.clear();
    dispatches.clear();
    frames = {};
  }

protected:
  std::span<const Dispatch> prepared_dispatches() const noexcept {
    return dispatches;
  }

  const VulkanDispatchCorrelation &dispatch_correlation() const noexcept {
    return correlation;
  }

  void append(Dispatch dispatch) { dispatches.push_back(std::move(dispatch)); }

  VulkanBufferSlice next_frame() const {
    const auto offset = checked_mul(dispatches.size(), frame_stride);
    if (offset >= frames.size())
      throw std::logic_error("Float32 command frame inventory exhausted");
    return {runtime->place(), frames, offset, kFrameBytes};
  }

  template <class Push, std::size_t Ports>
  void shader(Push push, std::span<const std::uint32_t> words,
              VulkanKernelId kernel, VulkanDispatchWorkgroups groups,
              const std::array<VulkanBufferSlice, Ports> &ports,
              std::span<const std::uint32_t> scalar_words = {}) {
    const auto bank = next_frame();
    if (!scalar_words.empty())
      write_invocation_scalar_words(bank, Ports, scalar_words);
    std::vector<VulkanInvocationOperand> addresses;
    addresses.reserve(Ports);
    SingleGpuFloat32DispatchObservation observation;
    VulkanDeviceWorkload workload;
    for (std::size_t index = 0; index < Ports; ++index) {
      addresses.push_back({ports[index], sizeof(float), {}});
      if (index + 1 == Ports) {
        observation.outputs.push_back(ports[index]);
        workload.output_bytes = ports[index].size_bytes;
      } else {
        observation.inputs.push_back(ports[index]);
        workload.input_bytes =
            checked_add(workload.input_bytes, ports[index].size_bytes);
      }
    }
    const detail::SingleGpuFloat32InternalShaderInvocation arguments{
        bank, addresses, VulkanComputePipelineVariant::Canonical, words,
        offsetof(Push, argument_address)};
    dispatches.push_back(detail::prepare_single_gpu_float32_internal_shader(
        {runtime,
         words,
         {ports.begin(), ports.end()},
         std::as_bytes(std::span(&push, 1)),
         kernel,
         groups,
         correlation,
         workload,
         VulkanComputePipelineVariant::Canonical,
         std::move(observation)},
        &arguments));
  }

private:
  Runtime runtime;
  std::size_t frame_stride;
  VulkanDeviceBuffer frames;
  VulkanDispatchCorrelation correlation;
  std::vector<Dispatch> dispatches;
  std::vector<Dispatch *> ordered;
  std::vector<vk::CommandBuffer> scratch;
};

} // namespace vulformer::float32_vulkan

#endif
