#include "vulkan_gemm.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "model_utils.hpp"
#include "place.hpp"
#include "vulkan_dispatch.hpp"
#include "vulkan_runtime.hpp"
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.hpp>

#ifdef VULFORMER_ENABLE_VULKAN
#include "shaders/prepared_gemm_fp32.spv.hpp"

namespace vulformer {

namespace {

struct PushConstants {
  uint32_t n;
  uint32_t d;
  uint32_t b;
  uint32_t has_bias;
  uint64_t weight_address;
  uint64_t bias_address;
  uint64_t input_address;
  uint64_t output_address;
};
static_assert(sizeof(PushConstants) == 48);
static_assert(offsetof(PushConstants, weight_address) == 16);

class VulkanPreparedGemmImpl : public PreparedGemmImpl {
public:
  VulkanPreparedGemmImpl(const PreparedGemmSpec &spec)
      : input_dim_(spec.input_dim), output_dim_(spec.output_dim),
        place_(spec.place), label_(spec.label) {

    runtime_ = get_vulkan_runtime_for_place(spec.place);

    // Upload weights
    size_t weight_size = (size_t)input_dim_ * output_dim_ * sizeof(float);
    weight_buffer_ = runtime_->create_buffer(
        weight_size, vk::BufferUsageFlagBits::eStorageBuffer,
        vk::MemoryPropertyFlagBits::eHostVisible |
            vk::MemoryPropertyFlagBits::eHostCoherent);
    weight_buffer_.upload(spec.weight_source.borrowed_ptr, weight_size);

    // Upload bias if exists
    has_bias_ =
        (spec.bias_source.kind == WeightSourceKind::BorrowedHostPointer);
    if (has_bias_) {
      size_t bias_size = (size_t)output_dim_ * sizeof(float);
      bias_buffer_ = runtime_->create_buffer(
          bias_size, vk::BufferUsageFlagBits::eStorageBuffer,
          vk::MemoryPropertyFlagBits::eHostVisible |
              vk::MemoryPropertyFlagBits::eHostCoherent);
      bias_buffer_.upload(spec.bias_source.borrowed_ptr, bias_size);
    }

    // Prepare shader and pipeline
    shader_module_ =
        runtime_->create_compute_shader_module(kPreparedGemmFp32Spv);

    vk::PushConstantRange push_constant_range(vk::ShaderStageFlagBits::eCompute,
                                              0, sizeof(PushConstants));
    vk::PipelineLayoutCreateInfo pipeline_layout_info(
        {}, 0, nullptr, 1, &push_constant_range);
    pipeline_layout_ =
        runtime_->device().createPipelineLayoutUnique(pipeline_layout_info);

    vk::ComputePipelineCreateInfo pipeline_info(
        {}, {{}, vk::ShaderStageFlagBits::eCompute, *shader_module_, "main"},
        *pipeline_layout_);
    auto result =
        runtime_->device().createComputePipelineUnique({}, pipeline_info);
    if (result.result != vk::Result::eSuccess) {
      throw std::runtime_error("Failed to create compute pipeline");
    }
    pipeline_ = std::move(result.value);

  }

  void execute(const PreparedGemmExecutionRequest &request) const override {
    std::lock_guard<std::mutex> lock(execute_mutex_);
    if (!request.input)
      throw std::runtime_error(
          "VulkanPreparedGemmImpl::execute: input is null");
    if (!request.output)
      throw std::runtime_error(
          "VulkanPreparedGemmImpl::execute: output is null");
    if (request.b <= 0)
      throw std::runtime_error(
          "VulkanPreparedGemmImpl::execute: b must be > 0");

    size_t input_size = (size_t)input_dim_ * request.b * sizeof(float);
    size_t output_size = (size_t)output_dim_ * request.b * sizeof(float);

    VulkanDeviceBuffer input_buffer = runtime_->create_buffer(
        input_size, vk::BufferUsageFlagBits::eStorageBuffer,
        vk::MemoryPropertyFlagBits::eHostVisible |
            vk::MemoryPropertyFlagBits::eHostCoherent);
    VulkanDeviceBuffer output_buffer = runtime_->create_buffer(
        output_size, vk::BufferUsageFlagBits::eStorageBuffer,
        vk::MemoryPropertyFlagBits::eHostVisible |
            vk::MemoryPropertyFlagBits::eHostCoherent);

    input_buffer.upload(request.input, input_size);

    auto lease = runtime_->acquire_command_buffer();
    std::optional<VulkanCommandPoolLaneAccess> recording(lease.acquire_host_access());
    auto cmd = recording->command_buffer();

    cmd.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline_);

    PushConstants pcs;
    pcs.n = input_dim_;
    pcs.d = output_dim_;
    pcs.b = request.b;
    pcs.has_bias = has_bias_ ? 1 : 0;
    // The command owns these addresses only until this synchronous execution
    // completes. The prepared object retains model storage throughout.
    pcs.weight_address = weight_buffer_.device_address();
    pcs.bias_address = has_bias_ ? bias_buffer_.device_address() : 0;
    pcs.input_address = input_buffer.device_address();
    pcs.output_address = output_buffer.device_address();

    cmd.pushConstants<PushConstants>(*pipeline_layout_,
                                     vk::ShaderStageFlagBits::eCompute, 0, pcs);

    uint32_t group_x = (output_dim_ + 15) / 16;
    uint32_t group_y = (request.b + 15) / 16;
    PreparedVulkanDispatch dispatch;
    VulkanDispatchCorrelation correlation;
    correlation.command_generation = runtime_->next_command_generation();
    correlation.packed_rows = static_cast<std::size_t>(request.b);
    correlation.logical_range_end = static_cast<std::size_t>(output_dim_);
    if (prepare_vulkan_dispatch(runtime_,
                                vulkan_gemm_kernel_identity(
                                    PhysicalGemmKernelFamily::VulkanFloat32, 1),
                                {group_x, group_y, 1}, correlation, dispatch) !=
        VulkanDispatchPrepareStatus::Prepared)
      throw std::runtime_error("Vulkan GEMM timing capacity exhausted");
    dispatch.encode(cmd);
    cmd.end();
    recording.reset();
    lease.mark_submitted();

    vk::SubmitInfo submit_info(0, nullptr, nullptr, 1, &cmd);
    {
      std::lock_guard queue_lock(runtime_->queue_mutex());
      runtime_->submit_compute_queue(submit_info, nullptr);
      dispatch.mark_submitted();
      runtime_->wait_for_compute_queue_idle();
    }
    lease.mark_settled();
    dispatch.consume_after_completion();

    output_buffer.download(request.output, output_size);
  }

  void
  execute_n_range(const PreparedGemmNRangeExecutionRequest &) const override {
    throw std::runtime_error(
        "VulkanPreparedGemmImpl::execute_n_range: unsupported backend");
  }

  void execute_resident(
      const PreparedGemmResidentExecutionRequest &request) const override {
    std::lock_guard<std::mutex> lock(execute_mutex_);
    if (request.b <= 0)
      throw std::runtime_error(
          "VulkanPreparedGemmImpl::execute_resident: b must be > 0");

    const VulkanBufferSlice *in_slice =
        std::get_if<VulkanBufferSlice>(&request.input);
    const VulkanBufferSlice *out_slice =
        std::get_if<VulkanBufferSlice>(&request.output);

    if (!in_slice || !out_slice) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "Vulkan backend requires VulkanBufferSlice");
    }

    if (!in_slice->place.is_gpu() || !out_slice->place.is_gpu()) {
      throw std::runtime_error(
          "VulkanPreparedGemmImpl::execute_resident: slices must be on GPU");
    }
    if (in_slice->place.device_id != 0 || out_slice->place.device_id != 0) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "currently supports only local_gpu(0)");
    }
    if (place_.device_id != 0) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "PreparedGemm must be on local_gpu(0)");
    }

    if (in_slice->place != in_slice->buffer.place()) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "input slice place mismatch with buffer place");
    }
    if (out_slice->place != out_slice->buffer.place()) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "output slice place mismatch with buffer place");
    }

    // Validate alignment
    if (in_slice->offset_bytes % sizeof(float) != 0) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "input offset must be aligned to sizeof(float)");
    }
    if (out_slice->offset_bytes % sizeof(float) != 0) {
      throw std::runtime_error(
          "VulkanPreparedGemmImpl::execute_resident: output offset must be "
          "aligned to sizeof(float)");
    }

    // Validate bounds
    if (in_slice->size_bytes > in_slice->buffer.size()) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "input slice size_bytes exceeds buffer size");
    }
    if (out_slice->size_bytes > out_slice->buffer.size()) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "output slice size_bytes exceeds buffer size");
    }

    size_t needed_in = checked_mul(
        checked_mul((size_t)request.b, (size_t)input_dim_), sizeof(float));
    size_t needed_out = checked_mul(
        checked_mul((size_t)request.b, (size_t)output_dim_), sizeof(float));

    if (in_slice->offset_bytes > in_slice->size_bytes ||
        needed_in > in_slice->size_bytes - in_slice->offset_bytes) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "input slice out of bounds");
    }
    if (out_slice->offset_bytes > out_slice->size_bytes ||
        needed_out > out_slice->size_bytes - out_slice->offset_bytes) {
      throw std::runtime_error("VulkanPreparedGemmImpl::execute_resident: "
                               "output slice out of bounds");
    }

    auto lease = runtime_->acquire_command_buffer();
    std::optional<VulkanCommandPoolLaneAccess> recording(lease.acquire_host_access());
    auto cmd = recording->command_buffer();

    cmd.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline_);

    PushConstants pcs;
    pcs.n = input_dim_;
    pcs.d = output_dim_;
    pcs.b = request.b;
    pcs.has_bias = has_bias_ ? 1 : 0;
    // Preserve the resident slice displacement in the pointer itself.
    pcs.weight_address = weight_buffer_.device_address();
    pcs.bias_address = has_bias_ ? bias_buffer_.device_address() : 0;
    pcs.input_address = in_slice->buffer.device_address() + in_slice->offset_bytes;
    pcs.output_address = out_slice->buffer.device_address() + out_slice->offset_bytes;

    cmd.pushConstants<PushConstants>(*pipeline_layout_,
                                     vk::ShaderStageFlagBits::eCompute, 0, pcs);

    uint32_t group_x = (output_dim_ + 15) / 16;
    uint32_t group_y = (request.b + 15) / 16;
    PreparedVulkanDispatch dispatch;
    VulkanDispatchCorrelation correlation;
    correlation.command_generation = runtime_->next_command_generation();
    correlation.packed_rows = static_cast<std::size_t>(request.b);
    correlation.logical_range_end = static_cast<std::size_t>(output_dim_);
    if (prepare_vulkan_dispatch(runtime_,
                                vulkan_gemm_kernel_identity(
                                    PhysicalGemmKernelFamily::VulkanFloat32, 1),
                                {group_x, group_y, 1}, correlation, dispatch) !=
        VulkanDispatchPrepareStatus::Prepared)
      throw std::runtime_error("Vulkan GEMM timing capacity exhausted");
    dispatch.encode(cmd);
    cmd.end();
    recording.reset();
    lease.mark_submitted();

    vk::SubmitInfo submit_info(0, nullptr, nullptr, 1, &cmd);
    {
      std::lock_guard queue_lock(runtime_->queue_mutex());
      runtime_->submit_compute_queue(submit_info, nullptr);
      dispatch.mark_submitted();
      runtime_->wait_for_compute_queue_idle();
    }
    lease.mark_settled();
    dispatch.consume_after_completion();
  }

  int input_dim() const override { return input_dim_; }
  int output_dim() const override { return output_dim_; }
  GemmBackendKind backend_kind() const override {
    return GemmBackendKind::Vulkan;
  }
  const Place &place() const override { return place_; }
  const std::string &label() const override { return label_; }

private:
  int input_dim_;
  int output_dim_;
  Place place_;
  std::string label_;
  bool has_bias_ = false;
  mutable std::mutex execute_mutex_;

  std::shared_ptr<VulkanRuntime> runtime_;
  VulkanDeviceBuffer weight_buffer_;
  VulkanDeviceBuffer bias_buffer_;
  vk::UniqueShaderModule shader_module_;
  vk::UniquePipelineLayout pipeline_layout_;
  vk::UniquePipeline pipeline_;
};

} // namespace

std::shared_ptr<const PreparedGemmImpl>
make_vulkan_prepared_gemm_impl(const PreparedGemmSpec &spec) {
  if (!spec.place.is_gpu()) {
    throw std::runtime_error("PreparedGemm: Vulkan backend requires GPU place");
  }
  if (!spec.place.is_local_only()) {
    throw std::runtime_error(
        "PreparedGemm: Vulkan backend requires local place for now");
  }
  if (spec.place.device_id != 0) {
    throw std::runtime_error(
        "VulkanPreparedGemmImpl currently supports only local_gpu(0)");
  }

  if (spec.weight_source.kind != WeightSourceKind::BorrowedHostPointer) {
    throw std::runtime_error("PreparedGemm: Vulkan backend requires "
                             "BorrowedHostPointer weight source");
  }
  if (!spec.weight_source.borrowed_ptr) {
    throw std::runtime_error(
        "PreparedGemm: BorrowedHostPointer weight source has null pointer");
  }

  if (spec.bias_source.kind == WeightSourceKind::BorrowedHostPointer) {
    if (!spec.bias_source.borrowed_ptr) {
      throw std::runtime_error(
          "PreparedGemm: BorrowedHostPointer bias source has null pointer");
    }
  } else if (spec.bias_source.kind != WeightSourceKind::None) {
    throw std::runtime_error(
        "PreparedGemm: Unsupported bias source kind for Vulkan backend");
  }

  return std::make_shared<VulkanPreparedGemmImpl>(spec);
}

} // namespace vulformer

#endif // VULFORMER_ENABLE_VULKAN
