#include "execution/architectures/vision/gemma4_unified_vision_vulkan.hpp"

#include "execution/architectures/vision/vision_vulkan_dispatch_batch.hpp"
#include "shaders/gemma4_unified_vision_positions.spv.hpp"

namespace vulformer {
namespace {

using namespace vision_vulkan;

struct DeviceAffine {
  DeviceAffine(const Runtime &runtime, const Gemma4UnifiedVisionAffine &affine)
      : weight(upload(runtime, affine.weight.tensor(),
                      affine.weight.tensor().desc())),
        bias(upload(runtime, affine.bias.tensor(),
                    affine.bias.tensor().desc())) {}
  TensorHandle weight, bias;
};

struct PositionPush {
  std::uint32_t width, patch_columns, position_count, padding = 0;
  std::uint64_t argument_address = 0;
};
static_assert(sizeof(PositionPush) == 24);

// Unpack, three affine norms, two GEMMs, position addition and RMSNorm.
constexpr std::size_t dispatch_count = 8;

class Recording final : public DispatchBatch {
public:
  using DispatchBatch::DispatchBatch;

  void add_positions(const TensorHandle &input, const TensorHandle &positions,
                     const TensorHandle &output, std::size_t patch_columns,
                     std::size_t position_count) {
    constexpr std::size_t columns_per_group = 64;
    const auto rows = shader_dimension(input.desc().shape[0]);
    const auto width = shader_dimension(input.desc().shape[1]);
    const std::array operands{slice(input), slice(positions), slice(output)};
    shader(
        PositionPush{width, shader_dimension(patch_columns),
                     shader_dimension(position_count)},
        k_gemma4_unified_vision_positions_spv,
        VulkanKernelId::Gemma4UnifiedVisionPositions,
        {shader_dimension(checked_ceil_div(width, columns_per_group)), rows, 1},
        operands);
  }

  void project_input_norm(const TensorHandle &input,
                          const TensorHandle &unit_scale,
                          const TensorHandle &output,
                          VulkanActivationKernelBinding activation,
                          float epsilon) {
    SingleGpuFloat32RmsNormSpec spec;
    spec.input = slice(input);
    spec.output = slice(output);
    spec.weight = slice(unit_scale);
    spec.packed_rows = input.desc().shape[0];
    spec.width = input.desc().shape[1];
    spec.epsilon = epsilon;
    spec.activation = activation;
    spec.correlation = dispatch_correlation();
    const auto bank = next_frame();
    append(prepare_single_gpu_float32_rmsnorm(spec, &bank));
  }
};

TensorHandle ones(const Runtime &runtime, std::int64_t width) {
  const auto desc = TensorDesc::f32({width});
  const auto device = device_tensor(runtime, desc);
  const std::vector<float> values(width, 1.0f);
  auto buffer = slice(device);
  buffer.buffer.upload(values.data(), desc.byte_size, buffer.offset_bytes);
  return device;
}

} // namespace

class VulkanGemma4UnifiedVisionProjector::Impl {
public:
  Impl(const Gemma4UnifiedVisionPackage &model, Runtime runtime)
      : runtime(std::move(runtime)), geometry(model.geometry),
        float32(select_vulkan_activation_storage(
            ActivationStorageMode::Float32, ComputationMode::Performance,
            this->runtime->capability_snapshot())),
        bfloat16(select_vulkan_activation_storage(
            ActivationStorageMode::BFloat16, ComputationMode::Performance,
            this->runtime->capability_snapshot())),
        input_norm(this->runtime, model.input_norm),
        patch_projection(this->runtime, model.patch_projection),
        patch_norm(this->runtime, model.patch_norm),
        position_norm(this->runtime, model.position_norm),
        positions(upload(this->runtime, model.positions.tensor(),
                         model.positions.tensor().desc())),
        unit_scale(ones(this->runtime, geometry.hidden_width)),
        output_projection(upload(this->runtime,
                                 model.output_projection.tensor(),
                                 model.output_projection.tensor().desc())) {}

  Runtime runtime;
  Gemma4UnifiedImageGeometry geometry;
  VulkanActivationStorageSelection float32, bfloat16;
  DeviceAffine input_norm, patch_projection, patch_norm, position_norm;
  TensorHandle positions, unit_scale, output_projection;
};

VulkanGemma4UnifiedVisionProjector::VulkanGemma4UnifiedVisionProjector(
    const Gemma4UnifiedVisionPackage &model, Runtime runtime) {
  if (!runtime)
    throw std::invalid_argument(
        "Gemma 4 Unified vision needs a Vulkan runtime");
  impl_ = std::make_shared<Impl>(model, std::move(runtime));
}

VulkanGemma4UnifiedVisionProjector::~VulkanGemma4UnifiedVisionProjector() =
    default;

std::optional<TensorHandle> VulkanGemma4UnifiedVisionProjector::project(
    ModelExecutionRequestId request, const TensorHandle &pixels,
    std::stop_token cancellation) const {
  if (cancellation.stop_requested())
    return std::nullopt;
  const auto &model = *impl_;
  const auto &g = model.geometry;
  const auto rows = g.validate_pixels(pixels);
  const auto columns = pixels.desc().shape[2] / g.patch_side;
  const auto &runtime = model.runtime;
  const auto device_input = upload(runtime, pixels, pixels.desc());
  const auto patches =
      device_tensor(runtime, TensorDesc::f32({rows, g.patch_width}));
  const auto normalized_patches = device_tensor(runtime, patches.desc());
  const auto hidden =
      device_tensor(runtime, TensorDesc::f32({rows, g.hidden_width}));
  const auto normalized = device_tensor(runtime, hidden.desc());
  const auto projection_input =
      device_tensor(runtime, TensorDesc::bf16({rows, g.hidden_width}));
  const auto output =
      device_tensor(runtime, TensorDesc::f32({rows, g.output_width}));

  Recording recording(runtime, dispatch_count);
  recording.set_unit(make_layer_unit_identity(request, 0));
  recording.unpack(device_input, patches, g.patch_side);
  recording.normalize(patches, model.input_norm.weight, model.input_norm.bias,
                      normalized_patches, g.affine_norm_epsilon);
  recording.project(normalized_patches, model.patch_projection.weight,
                    &model.patch_projection.bias, hidden);
  recording.normalize(hidden, model.patch_norm.weight, model.patch_norm.bias,
                      normalized, g.affine_norm_epsilon);
  recording.add_positions(normalized, model.positions, hidden, columns,
                          g.position_count);
  recording.normalize(hidden, model.position_norm.weight,
                      model.position_norm.bias, normalized,
                      g.affine_norm_epsilon);
  recording.project_input_norm(
      normalized, model.unit_scale, projection_input,
      vulkan_activation_kernel_binding(model.float32, model.bfloat16),
      g.projection_norm_epsilon);
  recording.project(
      projection_input, model.output_projection, nullptr, output,
      vulkan_activation_kernel_binding(model.bfloat16, model.float32));
  if (cancellation.stop_requested())
    return std::nullopt;
  recording.submit();
  recording.complete();
  if (cancellation.stop_requested())
    return std::nullopt;
  return output;
}

} // namespace vulformer
