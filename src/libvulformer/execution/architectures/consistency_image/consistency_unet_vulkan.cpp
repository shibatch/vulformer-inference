#include "execution/architectures/consistency_image/consistency_unet_vulkan.hpp"

#include "execution/vulkan_provider/float32_vulkan_dispatch_batch.hpp"
#include "shaders/float32_image_layout.spv.hpp"

namespace vulformer::consistency_image {
namespace {

using namespace float32_vulkan;

constexpr auto storage_usage = vk::BufferUsageFlagBits::eStorageBuffer |
                               vk::BufferUsageFlagBits::eTransferSrc |
                               vk::BufferUsageFlagBits::eTransferDst;

VulkanDeviceBuffer storage(const Runtime &runtime, std::size_t bytes) {
  return runtime->create_buffer(bytes, storage_usage,
                                vk::MemoryPropertyFlagBits::eDeviceLocal);
}

enum class ImageLayout : std::uint32_t {
  PackConvolution,
  ToPixelRows,
  ToChannelPlanes,
  Concatenate,
  ScaleAndShift,
  AveragePool,
  NearestExpand,
};

struct LayoutPush {
  ImageLayout operation;
  std::uint32_t input_width, input_height, channels;
  std::uint32_t output_width, output_height, kernel, input_elements;
  std::uint32_t output_elements, groups_per_row;
  std::uint64_t argument_address = 0;
};
static_assert(offsetof(LayoutPush, argument_address) == 40);

class Recording final : public DispatchBatch {
public:
  Recording(const Runtime &runtime, std::size_t dispatches)
      : DispatchBatch(runtime, dispatches),
        max_groups_x_(runtime->capability_snapshot().max_workgroup_count_x) {}

  void layout(ImageLayout kind, Shape input, Shape output, int kernel,
              std::size_t elements,
              const std::array<VulkanBufferSlice, 3> &ports) {
    constexpr std::size_t threads = 64;
    const auto count = checked_ceil_div(elements, threads);
    const auto groups_x = std::min(count, max_groups_x_);
    const auto groups_y = checked_ceil_div(count, groups_x);
    shader(LayoutPush{kind, shader_dimension(input.width),
                      shader_dimension(input.height),
                      shader_dimension(input.channels),
                      shader_dimension(output.width),
                      shader_dimension(output.height), shader_dimension(kernel),
                      shader_dimension(input.elements()),
                      shader_dimension(elements), shader_dimension(groups_x)},
           k_float32_image_layout_spv, VulkanKernelId::Float32ImageLayout,
           {shader_dimension(groups_x), shader_dimension(groups_y), 1}, ports);
  }

private:
  std::size_t max_groups_x_;
};

struct PackingSize {
  std::size_t columns, inputs, outputs;
  PackingSize(Shape in, Shape out, int kernel)
      : columns(checked_mul(std::size_t(in.channels), kernel * kernel)),
        inputs(checked_mul(columns, in.pixels())), outputs(out.elements()) {}
};

std::size_t bytes(std::size_t elements) {
  (void)shader_dimension(elements);
  return checked_mul(elements, sizeof(float));
}

std::size_t command_count(std::span<const Operation> program) {
  auto result = program.size();
  for (const auto &op : program) {
    if (op.kind == OperationKind::Convolution)
      result =
          checked_add(result, std::size_t{2}); // Pack, GEMM, planar output.
  }
  return result;
}

} // namespace

class VulkanUnet::Prepared {
public:
  Prepared(std::shared_ptr<const Unet> model, Runtime runtime)
      : model_(std::move(model)), runtime_(std::move(runtime)) {
    if (!model_ || !runtime_)
      throw std::invalid_argument(
          "Consistency model and Vulkan device are required");
    allocate_workspace();
    upload_weights();
  }

  std::span<const float> predict(std::span<const float> image, float timestep,
                                 int class_id, const Trace &trace) {
    if (image.size() != shape(model_->image).elements())
      throw std::invalid_argument("Consistency U-Net input extent differs");
    model_->encode_time(timestep, time_);
    const auto label = model_->class_features(class_id);
    upload(image, buffer(model_->image));
    upload(time_, buffer(model_->time));
    upload(label, buffer(model_->label));

    const std::span<const Operation> program = model_->operations;
    if (trace) {
      std::size_t begin = 0;
      for (std::size_t i = 0; i < program.size(); ++i) {
        if (program[i].checkpoint.empty())
          continue;
        execute(program.subspan(begin, i - begin + 1));
        begin = i + 1;
        const auto current = download(program[i].output);
        trace(program[i].checkpoint, current);
      }
      if (begin != program.size())
        execute(program.subspan(begin));
    } else {
      execute(program);
    }
    return download(model_->prediction);
  }

private:
  Shape shape(BufferId id) const { return model_->buffers[id].shape; }

  VulkanBufferSlice view(const VulkanDeviceBuffer &backing, std::size_t size,
                         std::size_t offset = 0) const {
    return {runtime_->place(), backing, offset, size, {}};
  }

  VulkanBufferSlice buffer(BufferId id) const {
    const auto &binding = model_->buffers[id];
    return view(slots_[binding.slot], bytes(binding.shape.elements()));
  }

  VulkanBufferSlice parameter(ParameterId id) const {
    return view(weights_, bytes(model_->parameters[id].size()), offsets_[id]);
  }

  void allocate_workspace() {
    for (const auto size : model_->slot_elements)
      slots_.push_back(storage(runtime_, bytes(size)));
    std::size_t inputs = 0, outputs = 0;
    for (const auto &op : model_->operations) {
      if (op.kind != OperationKind::Convolution)
        continue;
      const PackingSize packing(shape(op.inputs[0]), shape(op.output),
                                op.extent);
      inputs = std::max(inputs, packing.inputs);
      outputs = std::max(outputs, packing.outputs);
    }
    packed_input_ = storage(runtime_, bytes(inputs));
    packed_output_ = storage(runtime_, bytes(outputs));
    time_.resize(shape(model_->time).elements());
    downloaded_.reserve(shape(model_->prediction).elements());
  }

  void upload_weights() {
    // Rows use Float32 and existing GEMM recipes can vector-load from a
    // 16-byte-aligned base. Honor a larger alignment if the runtime has one.
    const auto alignment = std::max<std::size_t>(
        4 * sizeof(float),
        runtime_->capability_snapshot().min_storage_buffer_offset_alignment);
    std::size_t extent = 0;
    offsets_.resize(model_->parameters.size());
    for (std::size_t i = 0; i < offsets_.size(); ++i) {
      if (i == model_->class_embedding)
        continue;
      offsets_[i] = checked::try_align_up(extent, alignment).value();
      extent = checked_add(offsets_[i], bytes(model_->parameters[i].size()));
    }
    weights_ = storage(runtime_, extent);
    for (std::size_t i = 0; i < offsets_.size(); ++i) {
      if (i != model_->class_embedding)
        upload(model_->parameters[i], parameter(i));
    }
  }

  static void upload(std::span<const float> data, const VulkanBufferSlice &to) {
    to.buffer.upload(data.data(), data.size_bytes(), to.offset_bytes);
  }

  std::span<const float> download(BufferId id) {
    const auto from = buffer(id);
    downloaded_.resize(shape(id).elements());
    from.buffer.download(downloaded_.data(), from.size_bytes,
                         from.offset_bytes);
    return downloaded_;
  }

  void execute(std::span<const Operation> program) {
    Recording batch(runtime_, command_count(program));
    for (const auto &op : program)
      record(batch, op);
    batch.submit();
    batch.complete();
  }

  void convolution(Recording &batch, const Operation &op) const {
    const auto in = shape(op.inputs[0]);
    const auto out = shape(op.output);
    const PackingSize packing(in, out, op.extent);
    const auto packed = view(packed_input_, bytes(packing.inputs));
    const auto projected = view(packed_output_, bytes(packing.outputs));
    const auto src = buffer(op.inputs[0]);
    batch.layout(ImageLayout::PackConvolution, in, out, op.extent,
                 packing.inputs, {src, src, packed});
    batch.project(packed, parameter(op.parameters[0]),
                  parameter(op.parameters[1]), projected, in.pixels(),
                  packing.columns, out.channels);
    batch.layout(ImageLayout::ToChannelPlanes, out, out, 1, out.elements(),
                 {projected, projected, buffer(op.output)});
  }

  void record(Recording &batch, const Operation &op) const {
    const auto in = shape(op.inputs[0]);
    const auto g = shape(op.output);
    const auto src = buffer(op.inputs[0]);
    const auto dest = buffer(op.output);
    const auto layout = [&](ImageLayout kind, const VulkanBufferSlice &rhs) {
      batch.layout(kind, in, g, 1, g.elements(), {src, rhs, dest});
    };
    switch (op.kind) {
    case OperationKind::Convolution:
      convolution(batch, op);
      break;
    case OperationKind::Projection:
      batch.project(src, parameter(op.parameters[0]),
                    parameter(op.parameters[1]), dest, g.pixels(), in.channels,
                    g.channels);
      break;
    case OperationKind::GroupNorm:
      batch.normalize(src, parameter(op.parameters[0]),
                      parameter(op.parameters[1]), dest, op.extent,
                      g.elements() / op.extent, g.pixels(), g.channels,
                      op.epsilon, VulkanKernelId::Float32GroupNorm);
      break;
    case OperationKind::Silu:
      batch.activate(src, dest, g.elements(), SingleGpuFloat32UnaryKind::Silu);
      break;
    case OperationKind::Add:
      batch.add(src, buffer(op.inputs[1]), dest, g.channels, g.pixels());
      break;
    case OperationKind::Modulate:
      layout(ImageLayout::ScaleAndShift, buffer(op.inputs[1]));
      break;
    case OperationKind::Reduce:
      layout(ImageLayout::AveragePool, src);
      break;
    case OperationKind::Expand:
      layout(ImageLayout::NearestExpand, src);
      break;
    case OperationKind::Concatenate:
      layout(ImageLayout::Concatenate, buffer(op.inputs[1]));
      break;
    case OperationKind::ToRows:
      layout(ImageLayout::ToPixelRows, src);
      break;
    case OperationKind::ToPlanes:
      layout(ImageLayout::ToChannelPlanes, src);
      break;
    case OperationKind::Attention:
      batch.attend({src, buffer(op.inputs[1]), buffer(op.inputs[2]), dest},
                   g.pixels(), g.channels, op.extent);
      break;
    }
  }

  std::shared_ptr<const Unet> model_;
  Runtime runtime_;
  std::vector<VulkanDeviceBuffer> slots_;
  std::vector<std::size_t> offsets_;
  VulkanDeviceBuffer weights_, packed_input_, packed_output_;
  std::vector<float> time_, downloaded_;
};

VulkanUnet::VulkanUnet(std::shared_ptr<const Unet> model,
                       std::shared_ptr<VulkanRuntime> runtime)
    : prepared_(
          std::make_unique<Prepared>(std::move(model), std::move(runtime))) {}
VulkanUnet::~VulkanUnet() = default;
VulkanUnet::VulkanUnet(VulkanUnet &&) noexcept = default;
VulkanUnet &VulkanUnet::operator=(VulkanUnet &&) noexcept = default;

std::span<const float> VulkanUnet::predict(std::span<const float> image,
                                           float timestep, int class_id,
                                           const Trace &trace) {
  return prepared_->predict(image, timestep, class_id, trace);
}

} // namespace vulformer::consistency_image
