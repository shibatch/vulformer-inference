#include "execution/vulkan_provider/vulkan_parallel_residual.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "model_utils.hpp"
#include "shaders/parallel_residual_fp32.spv.hpp"

#include <array>
#include <stdexcept>

namespace vulformer {
namespace {

struct ResidualPush {
  std::uint32_t columns, streams, elements, operation;
  vk::DeviceAddress argument_address = 0;
};
static_assert(sizeof(ResidualPush) == 24);

std::uint32_t shader_extent(std::size_t value) {
  const auto narrowed = checked::try_narrow<std::uint32_t>(value);
  if (!value || !narrowed)
    throw std::invalid_argument("parallel residual shader extent is out of range");
  return narrowed.value();
}

} // namespace

PreparedSingleGpuFloat32Dispatch prepare_vulkan_parallel_residual(
    const VulkanParallelResidualSpec &spec, const VulkanBufferSlice &arguments) {
  const auto rows = shader_extent(spec.rows);
  const auto columns = shader_extent(spec.columns);
  const auto streams = shader_extent(spec.streams);
  const auto hidden_elements = checked_mul(rows, columns);
  const auto wide_elements = checked_mul(hidden_elements, streams);
  const auto scales = checked_mul(rows, streams);
  const std::array<VulkanBufferSlice, 4> operands{
      spec.input, spec.output, spec.extra, spec.block};
  std::array<std::size_t, 4> extents{};
  using Op = ParallelResidualOperation;
  switch (spec.operation) {
  case Op::ExpandEmbedding:
    extents = {hidden_elements, wide_elements};
    break;
  case Op::ActivateLowRank:
    extents = {hidden_elements, hidden_elements};
    break;
  case Op::Mix:
    extents = {wide_elements, hidden_elements, wide_elements};
    break;
  case Op::Inject:
    extents = {wide_elements, wide_elements, scales, hidden_elements};
    break;
  case Op::AddPle:
    extents = {wide_elements, wide_elements, wide_elements, wide_elements};
    break;
  case Op::GatePleValue:
    extents = {wide_elements, wide_elements, wide_elements, hidden_elements};
    break;
  case Op::JoinDraftInput:
    extents = {hidden_elements, checked_mul(wide_elements, std::size_t{2}), wide_elements};
    break;
  case Op::AddDraftInput:
    extents = {hidden_elements, wide_elements, wide_elements};
    break;
  default:
    throw std::invalid_argument("unknown parallel residual operation");
  }
  if (!spec.input.buffer.is_valid())
    throw std::invalid_argument("parallel residual requires a live Vulkan input");
  const auto runtime = spec.input.buffer.runtime();
  const auto elements = shader_extent(extents[1]);
  const auto output_bytes = checked_mul(elements, sizeof(float));
  validate_vulkan_operand_slice(spec.output, runtime->place(), output_bytes,
                                sizeof(float), "invalid parallel residual output");
  const auto output_range = bytes::try_size_byte_range(spec.output.offset_bytes, output_bytes);
  std::vector<VulkanBufferSlice> retained;
  std::vector<VulkanInvocationOperand> invocation_operands;
  SingleGpuFloat32DispatchObservation observation;
  VulkanDeviceWorkload workload{rows, columns, streams};
  for (std::size_t index = 0; index < operands.size() && extents[index]; ++index) {
    const auto &operand = operands[index];
    const auto length = checked_mul(shader_extent(extents[index]), sizeof(float));
    validate_vulkan_operand_slice(operand, runtime->place(), length, sizeof(float),
                                  "invalid parallel residual operand");
    retained.push_back(operand);
    invocation_operands.push_back({operand, sizeof(float), {}});
    if (index == 1) {
      observation.outputs.push_back(operand);
      workload.output_bytes = length;
      continue;
    }
    const bool exact_alias = index == 0 &&
        (spec.operation == Op::ActivateLowRank || spec.operation == Op::Inject ||
         spec.operation == Op::AddPle) &&
        operand.offset_bytes == spec.output.offset_bytes && length == output_bytes;
    if (operand.buffer.storage_identity() == spec.output.buffer.storage_identity() &&
        !exact_alias &&
        bytes::ranges_overlap(bytes::try_size_byte_range(operand.offset_bytes, length).value(),
                              output_range.value()))
      throw std::invalid_argument("parallel residual output overlaps an input");
    observation.inputs.push_back(operand);
    workload.input_bytes = checked_add(workload.input_bytes, length);
  }
  const ResidualPush push{columns, streams, elements,
                          static_cast<std::uint32_t>(spec.operation)};
  const auto groups = spec.operation == Op::GatePleValue
      ? shader_extent(scales)
      : checked::try_ceil_div(elements, std::uint32_t{128}).value();
  const detail::SingleGpuFloat32InternalShaderInvocation invocation{
      arguments, invocation_operands, VulkanComputePipelineVariant::Canonical,
      kParallelResidualFp32Spv, offsetof(ResidualPush, argument_address),
      spec.invocation_root};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, kParallelResidualFp32Spv, std::move(retained),
       std::as_bytes(std::span(&push, 1)), VulkanKernelId::Float32ParallelResidual,
       {groups, 1, 1}, spec.correlation, workload,
       VulkanComputePipelineVariant::Canonical, std::move(observation)},
      &invocation);
}

} // namespace vulformer
#endif
