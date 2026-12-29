#include "execution/architectures/consistency_image/consistency_unet.hpp"

#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_float32_spatial.hpp"
#include "gemm_backend.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace vulformer::consistency_image {
namespace {

CpuImageShape spatial(Shape s) { return {s.channels, s.height, s.width}; }

void resize(Shape src, Shape dst, bool expand, std::span<const float> input,
            std::span<float> output) {
  for (int c = 0; c < dst.channels; ++c) {
    const auto plane =
        input.subspan(static_cast<std::size_t>(c) * src.pixels(), src.pixels());
    for (int y = 0; y < dst.height; ++y) {
      for (int x = 0; x < dst.width; ++x) {
        if (expand) {
          output.front() = plane[(y / 2) * src.width + x / 2];
        } else {
          const auto first =
              static_cast<std::size_t>(2 * y) * src.width + 2 * x;
          output.front() =
              (plane[first] + plane[first + 1] + plane[first + src.width] +
               plane[first + src.width + 1]) *
              0.25f;
        }
        output = output.subspan(1);
      }
    }
  }
}

void transpose(Shape shape, bool to_rows, std::span<const float> input,
               std::span<float> output) {
  const auto pixels = static_cast<std::size_t>(shape.pixels());
  const auto channels = static_cast<std::size_t>(shape.channels);
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t p = 0; p < pixels; ++p) {
      const auto row = p * channels + c;
      const auto plane = c * pixels + p;
      if (to_rows)
        output[row] = input[plane];
      else
        output[plane] = input[row];
    }
  }
}

} // namespace

class CpuUnet::Prepared {
public:
  explicit Prepared(std::shared_ptr<const Unet> model)
      : model_(std::move(model)) {
    if (!model_)
      throw std::invalid_argument("Consistency U-Net package is missing");

    for (const auto elements : model_->slot_elements) {
      slots_.push_back(TensorStorage::make_host_for_overwrite(
          Place::local_cpu(), TensorMemoryKind::HostPageable,
          TensorDesc::f32({static_cast<std::int64_t>(elements)}).byte_size));
    }
    operations_.resize(model_->operations.size());
    for (std::size_t i = 0; i < operations_.size(); ++i)
      prepare(model_->operations[i], operations_[i]);
  }

  std::span<const float> predict(std::span<const float> image, float timestep,
                                 int class_id, const Trace &trace) {
    auto stage = data(model_->image);
    if (image.size() != stage.size())
      throw std::invalid_argument("Consistency U-Net input extent differs");
    model_->encode_time(timestep, data(model_->time));
    std::ranges::copy(model_->class_features(class_id),
                      data(model_->label).begin());
    std::ranges::copy(image, stage.begin());

    for (std::size_t i = 0; i < operations_.size(); ++i) {
      const auto &operation = model_->operations[i];
      run(operation, operations_[i]);
      if (trace && !operation.checkpoint.empty())
        trace(operation.checkpoint, data(operation.output));
    }
    return data(model_->prediction);
  }

private:
  struct PreparedOperation {
    std::optional<PreparedCpuFloat32SpatialConvolution> convolution;
    std::optional<PreparedCpuFloat32BidirectionalAttention> attention;
  };

  Shape shape(BufferId id) const { return model_->buffers[id].shape; }

  std::span<float> data(BufferId id) {
    const auto &buffer = model_->buffers[id];
    return {reinterpret_cast<float *>(slots_[buffer.slot]->host_ptr()),
            buffer.shape.elements()};
  }

  TensorHandle rows(BufferId id) const {
    const auto &buffer = model_->buffers[id];
    const auto desc =
        TensorDesc::f32({buffer.shape.pixels(), buffer.shape.channels});
    return {desc, slots_[buffer.slot], 0, desc.byte_size};
  }

  void prepare(const Operation &op, PreparedOperation &prepared) {
    if (op.kind == OperationKind::Convolution) {
      prepared.convolution.emplace(
          spatial(shape(op.inputs[0])), model_->parameters[op.parameters[0]],
          model_->parameters[op.parameters[1]], op.extent, 1, op.extent / 2,
          SpatialConvolutionDirection::Forward);
      prepared.convolution->reserve(convolution_scratch_);
    }
    if (op.kind == OperationKind::Attention) {
      prepared.attention.emplace(
          ModelExecutionTensorBinding::input(rows(op.inputs[0])),
          ModelExecutionTensorBinding::input(rows(op.inputs[1])),
          ModelExecutionTensorBinding::input(rows(op.inputs[2])),
          ModelExecutionTensorBinding::output(rows(op.output)), op.extent);
    }
  }

  void run(const Operation &op, const PreparedOperation &prepared) {
    const std::span<const float> lhs = data(op.inputs[0]);
    auto out = data(op.output);
    const auto g = shape(op.output);
    switch (op.kind) {
    case OperationKind::Convolution:
      prepared.convolution->execute(lhs, out, convolution_scratch_);
      break;
    case OperationKind::Projection:
      get_gemm_backend(GemmBackendKind::Cpu)
          ->execute({.output = out.data(),
                     .input = lhs.data(),
                     .weight = model_->parameters[op.parameters[0]].data(),
                     .bias = model_->parameters[op.parameters[1]].data(),
                     .n = shape(op.inputs[0]).channels,
                     .d = g.channels,
                     .b = g.pixels(),
                     .label = {}});
      break;
    case OperationKind::GroupNorm:
      cpu_float32_group_norm(lhs, out, spatial(g), op.extent,
                             model_->parameters[op.parameters[0]],
                             model_->parameters[op.parameters[1]], op.epsilon);
      break;
    case OperationKind::Silu:
      std::ranges::transform(lhs, out.begin(), cpu_float32_silu);
      break;
    case OperationKind::Add:
      std::ranges::transform(lhs, data(op.inputs[1]), out.begin(),
                             std::plus<float>());
      break;
    case OperationKind::Modulate: {
      const std::span<const float> modulation = data(op.inputs[1]);
      const auto pixels = static_cast<std::size_t>(g.pixels());
      for (int c = 0; c < g.channels; ++c) {
        const auto offset = static_cast<std::size_t>(c) * pixels;
        const float scale = 1.0f + modulation[c];
        const float shift = modulation[g.channels + c];
        std::ranges::transform(
            lhs.subspan(offset, pixels), out.begin() + offset,
            [&](float value) { return value * scale + shift; });
      }
      break;
    }
    case OperationKind::Reduce:
    case OperationKind::Expand:
      resize(shape(op.inputs[0]), g, op.kind == OperationKind::Expand, lhs,
             out);
      break;
    case OperationKind::Concatenate:
      std::ranges::copy(data(op.inputs[1]),
                        std::ranges::copy(lhs, out.begin()).out);
      break;
    case OperationKind::ToRows:
    case OperationKind::ToPlanes:
      transpose(g, op.kind == OperationKind::ToRows, lhs, out);
      break;
    case OperationKind::Attention:
      dense_.execute(*prepared.attention);
      break;
    }
  }

  std::shared_ptr<const Unet> model_;
  std::vector<std::shared_ptr<TensorStorage>> slots_;
  CpuSpatialConvolutionScratch convolution_scratch_;
  CpuFloat32DensePrimitiveExecutor dense_;
  std::vector<PreparedOperation> operations_;
};

CpuUnet::CpuUnet(std::shared_ptr<const Unet> model)
    : prepared_(std::make_unique<Prepared>(std::move(model))) {}
CpuUnet::~CpuUnet() = default;
CpuUnet::CpuUnet(CpuUnet &&) noexcept = default;
CpuUnet &CpuUnet::operator=(CpuUnet &&) noexcept = default;

std::span<const float> CpuUnet::predict(std::span<const float> image,
                                        float timestep, int class_id,
                                        const Trace &trace) {
  return prepared_->predict(image, timestep, class_id, trace);
}

} // namespace vulformer::consistency_image
