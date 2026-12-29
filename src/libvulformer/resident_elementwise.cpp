#include "resident_elementwise.hpp"
#include "core/checked/checked.hpp"
#include "model_utils.hpp"
#include "tensor_slice_lowering.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#ifdef VULFORMER_ENABLE_VULKAN
#include "shaders/elementwise_mul_fp32.spv.hpp"
#include "shaders/elementwise_silu_mul_fp32.spv.hpp"
#include "vulkan_dispatch.hpp"
#include "vulkan_runtime.hpp"
#endif

namespace vulformer {

const char *to_string(ResidentActivationKind kind) {
  switch (kind) {
  case ResidentActivationKind::Identity:
    return "Identity";
  case ResidentActivationKind::Silu:
    return "Silu";
  default:
    return "Unknown";
  }
}

namespace {

struct SliceRange {
  const void *storage_ptr = nullptr;
  std::size_t offset = 0;
  std::size_t size = 0;

  bool overlaps(const SliceRange &other) const {
    if (!storage_ptr || storage_ptr != other.storage_ptr)
      return false;
    if (size == 0 || other.size == 0)
      return false;
    return (offset < other.offset + other.size) &&
           (other.offset < offset + size);
  }
};

SliceRange get_range(const PreparedGemmBufferSlice &slice, int element_count) {
  SliceRange r;
  std::size_t bytes =
      checked_mul(static_cast<std::size_t>(element_count), sizeof(float));
  if (std::holds_alternative<HostBufferSlice>(slice)) {
    auto &s = std::get<HostBufferSlice>(slice);
    r.storage_ptr = s.data;
    r.offset = s.offset_bytes;
    r.size = bytes;
  } else {
#ifdef VULFORMER_ENABLE_VULKAN
    auto &s = std::get<VulkanBufferSlice>(slice);
    // For Vulkan, we use the internal buffer handle as storage identity.
    // We cast the VkBuffer to void* for use in SliceRange.
    r.storage_ptr = reinterpret_cast<const void *>(
        static_cast<VkBuffer>(s.buffer.buffer()));
    r.offset = s.offset_bytes;
    r.size = bytes;
#endif
  }
  return r;
}

} // namespace

void ResidentActivationMultiplyRequest::validate() const {
  if (element_count <= 0) {
    throw std::runtime_error(
        "ResidentActivationMultiplyRequest: element_count must be > 0");
  }

  const Place *place = nullptr;
  auto check_slice = [&](const PreparedGemmBufferSlice &slice,
                         const char *name) {
    if (std::holds_alternative<HostBufferSlice>(slice)) {
      auto &s = std::get<HostBufferSlice>(slice);
      if (!s.place.is_cpu())
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " is HostBufferSlice but has non-CPU place");
      if (!s.data)
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " data is null");
      if (s.offset_bytes % sizeof(float) != 0)
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " offset must be float-aligned");
      std::size_t needed =
          checked_mul(static_cast<std::size_t>(element_count), sizeof(float));
      if (s.offset_bytes > s.size_bytes ||
          needed > s.size_bytes - s.offset_bytes) {
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " slice out of bounds");
      }
      if (!place)
        place = &s.place;
      else if (*place != s.place)
        throw std::runtime_error(
            "ResidentActivationMultiplyRequest: mismatched places");
    } else {
#ifdef VULFORMER_ENABLE_VULKAN
      auto &s = std::get<VulkanBufferSlice>(slice);
      if (!s.place.is_gpu())
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " is VulkanBufferSlice but has non-GPU place");
      if (!s.buffer.is_valid())
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " buffer is invalid");
      if (s.place != s.buffer.place())
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " slice/buffer place mismatch");
      if (s.offset_bytes % sizeof(float) != 0)
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " offset must be float-aligned");
      std::size_t needed =
          checked_mul(static_cast<std::size_t>(element_count), sizeof(float));
      if (s.offset_bytes > s.size_bytes ||
          needed > s.size_bytes - s.offset_bytes) {
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: ") + name +
            " slice out of bounds");
      }
      if (!place)
        place = &s.place;
      else if (*place != s.place)
        throw std::runtime_error(
            "ResidentActivationMultiplyRequest: mismatched places");
#else
      throw std::runtime_error("ResidentActivationMultiplyRequest: Vulkan "
                               "slice used but Vulkan is disabled");
#endif
    }
  };

  check_slice(lhs, "lhs");
  check_slice(rhs, "rhs");
  check_slice(output, "output");

  if (activation != ResidentActivationKind::Identity &&
      activation != ResidentActivationKind::Silu) {
    throw std::runtime_error(
        "ResidentActivationMultiplyRequest: unsupported activation kind");
  }

  // Overlap check
  auto r_lhs = get_range(lhs, element_count);
  auto r_rhs = get_range(rhs, element_count);
  auto r_out = get_range(output, element_count);

  auto check_overlap = [&](const SliceRange &r_in, const char *name) {
    if (r_out.overlaps(r_in)) {
      bool exact = (r_out.storage_ptr == r_in.storage_ptr &&
                    r_out.offset == r_in.offset);
      if (!exact) {
        throw std::runtime_error(
            std::string("ResidentActivationMultiplyRequest: partial overlap "
                        "detected between output and ") +
            name + " (only exact in-place allowed)");
      }
    }
  };

  check_overlap(r_lhs, "lhs");
  check_overlap(r_rhs, "rhs");
}

namespace {

void run_cpu(const ResidentActivationMultiplyRequest &request,
             const std::string &label) {
  auto &hl = std::get<HostBufferSlice>(request.lhs);
  auto &hr = std::get<HostBufferSlice>(request.rhs);
  auto &ho = std::get<HostBufferSlice>(request.output);

  const float *l_ptr = reinterpret_cast<const float *>(
      static_cast<const std::byte *>(hl.data) + hl.offset_bytes);
  const float *r_ptr = reinterpret_cast<const float *>(
      static_cast<const std::byte *>(hr.data) + hr.offset_bytes);
  float *o_ptr = reinterpret_cast<float *>(static_cast<std::byte *>(ho.data) +
                                           ho.offset_bytes);

  if (request.activation == ResidentActivationKind::Identity) {
    for (int i = 0; i < request.element_count; ++i) {
      o_ptr[i] = l_ptr[i] * r_ptr[i];
    }
  } else if (request.activation == ResidentActivationKind::Silu) {
    for (int i = 0; i < request.element_count; ++i) {
      float x = l_ptr[i];
      float silu_x = x / (1.0f + std::exp(-x));
      o_ptr[i] = silu_x * r_ptr[i];
    }
  } else {
    throw std::runtime_error(label + ": Unsupported activation on CPU");
  }
}

#ifdef VULFORMER_ENABLE_VULKAN
void run_vulkan(const ResidentActivationMultiplyRequest &request,
                const std::string &label) {
  auto &vl = std::get<VulkanBufferSlice>(request.lhs);
  auto &vr = std::get<VulkanBufferSlice>(request.rhs);
  auto &vo = std::get<VulkanBufferSlice>(request.output);

  auto runtime = get_vulkan_runtime_for_place(vo.place);
  auto device = runtime->device();

  const uint32_t *shader_data = nullptr;
  std::size_t shader_size = 0;

  if (request.activation == ResidentActivationKind::Identity) {
    shader_data = kElementwiseMulFp32Spv.data();
    const auto size = checked::try_multiply(kElementwiseMulFp32Spv.size(),
                                            sizeof(uint32_t));
    if (!size)
      throw std::runtime_error("Size multiplication overflow");
    shader_size = size.value();
  } else if (request.activation == ResidentActivationKind::Silu) {
    shader_data = kElementwiseSiluMulFp32Spv.data();
    const auto size = checked::try_multiply(kElementwiseSiluMulFp32Spv.size(),
                                            sizeof(uint32_t));
    if (!size)
      throw std::runtime_error("Size multiplication overflow");
    shader_size = size.value();
  } else {
    throw std::runtime_error(label + ": Unsupported activation on Vulkan");
  }

  auto shader_module = runtime->create_compute_shader_module(
      {shader_data, shader_size / sizeof(std::uint32_t)});

  // Reuse the direct binary shader ABI. Slice addresses include their offsets;
  // the existing request keeps the buffers alive until queue completion.
  struct PushConstants {
    uint32_t n;
    uint32_t unused_offsets[3]{};
    uint64_t unused_argument_address = 0;
    uint64_t addresses[3];
  };
  static_assert(sizeof(PushConstants) == 48);
  static_assert(offsetof(PushConstants, addresses) == 24);
  const PushConstants pc{
      static_cast<uint32_t>(request.element_count), {}, 0,
      {vl.buffer.device_address() + vl.offset_bytes,
       vo.buffer.device_address() + vo.offset_bytes,
       vr.buffer.device_address() + vr.offset_bytes}};
  vk::PushConstantRange push_constant_range(vk::ShaderStageFlagBits::eCompute,
                                            0, sizeof(pc));
  vk::PipelineLayoutCreateInfo pipeline_layout_info({}, {}, push_constant_range);
  auto pipeline_layout =
      device.createPipelineLayoutUnique(pipeline_layout_info);

  vk::ComputePipelineCreateInfo pipeline_info(
      {}, {{}, vk::ShaderStageFlagBits::eCompute, *shader_module, "main"},
      *pipeline_layout);
  auto pipeline =
      device.createComputePipelineUnique(nullptr, pipeline_info).value;

  auto lease = runtime->acquire_command_buffer();
  std::optional<VulkanCommandPoolLaneAccess> recording(lease.acquire_host_access());
  auto cmd_buf = recording->command_buffer();

  cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  cmd_buf.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                        sizeof(pc), &pc);

  uint32_t groups = (pc.n + 255) / 256;
  const auto kernel = request.activation == ResidentActivationKind::Identity
                          ? VulkanKernelId::Float32ElementwiseMultiply
                          : VulkanKernelId::Float32SiluMultiply;
  PreparedVulkanDispatch dispatch;
  VulkanDispatchCorrelation correlation;
  correlation.command_generation = runtime->next_command_generation();
  correlation.logical_range_end =
      static_cast<std::size_t>(request.element_count);
  if (prepare_vulkan_dispatch(runtime, vulkan_kernel_identity(kernel),
                              {groups, 1, 1}, correlation, dispatch) !=
      VulkanDispatchPrepareStatus::Prepared)
    throw std::runtime_error(label + ": Vulkan timing capacity exhausted");
  dispatch.encode(cmd_buf);
  cmd_buf.end();
  recording.reset();
  lease.mark_submitted();

  vk::SubmitInfo submit_info({}, {}, cmd_buf);
  {
    std::lock_guard queue_lock(runtime->queue_mutex());
    runtime->submit_compute_queue(submit_info, nullptr);
    dispatch.mark_submitted();
    runtime->wait_for_compute_queue_idle();
  }
  lease.mark_settled();
  dispatch.consume_after_completion();
}
#endif

} // namespace

void execute_resident_activation_multiply(
    const ResidentActivationMultiplyRequest &request,
    const std::string &label) {
  request.validate();

  const Place *place = nullptr;
  if (std::holds_alternative<HostBufferSlice>(request.output)) {
    place = &std::get<HostBufferSlice>(request.output).place;
  } else {
#ifdef VULFORMER_ENABLE_VULKAN
    place = &std::get<VulkanBufferSlice>(request.output).place;
#endif
  }

  if (place->is_cpu()) {
    run_cpu(request, label);
  } else if (place->is_gpu()) {
#ifdef VULFORMER_ENABLE_VULKAN
    run_vulkan(request, label);
#else
    throw std::runtime_error(
        label + ": Vulkan execution requested but Vulkan is disabled");
#endif
  } else {
    throw std::runtime_error(label + ": Unsupported place " +
                             place->to_string());
  }
}

ResidentActivationMultiplyTaskNode::ResidentActivationMultiplyTaskNode(
    ResidentActivationMultiplyRequest request, std::string label)
    : request_(std::move(request)), label_(std::move(label)) {
  if (label_.empty()) {
    label_ = "ResidentActivationMultiplyTaskNode";
  }
}

std::unique_ptr<ResidentActivationMultiplyTaskNode>
ResidentActivationMultiplyTaskNode::from_tensor_handles(
    const TensorHandle &lhs, const TensorHandle &rhs,
    const TensorHandle &output, int n_elements,
    ResidentActivationKind activation, std::string label) {
  ResidentActivationMultiplyRequest req;
  req.lhs = tensor_handle_to_prepared_gemm_buffer_slice(lhs);
  req.rhs = tensor_handle_to_prepared_gemm_buffer_slice(rhs);
  req.output = tensor_handle_to_prepared_gemm_buffer_slice(output);
  req.element_count = n_elements;
  req.activation = activation;

  req.validate();

  auto node = std::make_unique<ResidentActivationMultiplyTaskNode>(
      std::move(req), std::move(label));
  node->lhs_pin_ = lhs;
  node->rhs_pin_ = rhs;
  node->output_pin_ = output;
  return node;
}

void ResidentActivationMultiplyTaskNode::run(TaskExecutionContext &) {
  execute_resident_activation_multiply(request_, label_);
}

} // namespace vulformer
