#include "execution/architectures/vision/siglip_vision_vulkan.hpp"

#include "execution/architectures/vision/siglip_vision_cpu.hpp"
#include "execution/architectures/vision/siglip_vision_program.hpp"
#include "execution/architectures/vision/vision_vulkan_dispatch_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;
using namespace vision_vulkan;

struct Affine {
  Affine(const Runtime &runtime, const SiglipVisionAffine &source)
      : weight(upload(runtime, source.weight.tensor(),
                      source.weight.tensor().desc())),
        bias(upload(runtime, source.bias.tensor(),
                    source.bias.tensor().desc())) {}

  TensorHandle weight;
  TensorHandle bias;
};

struct BlockParameters {
  BlockParameters(const Runtime &runtime,
                  const SiglipVisionBlockParameters &block)
      : attention_norm(runtime, block.attention_norm),
        query(runtime, block.query), key(runtime, block.key),
        value(runtime, block.value),
        attention_output(runtime, block.attention_output),
        mlp_norm(runtime, block.mlp_norm),
        mlp_expand(runtime, block.mlp_expand),
        mlp_contract(runtime, block.mlp_contract) {}

  Affine attention_norm, query, key, value, attention_output;
  Affine mlp_norm, mlp_expand, mlp_contract;
};

struct BlockWorkspace {
  BlockWorkspace(const Runtime &runtime, const SiglipVisionGeometry &geometry)
      : normalized(matrix(runtime, geometry)), query(matrix(runtime, geometry)),
        key(matrix(runtime, geometry)), value(matrix(runtime, geometry)),
        attended(matrix(runtime, geometry)),
        projection(matrix(runtime, geometry)),
        residual(matrix(runtime, geometry)),
        expanded(device_tensor(
            runtime,
            TensorDesc::f32({geometry.patch_count, geometry.mlp_width}))) {}

  static TensorHandle matrix(const Runtime &runtime,
                             const SiglipVisionGeometry &g) {
    return device_tensor(runtime,
                         TensorDesc::f32({g.patch_count, g.hidden_width}));
  }

  TensorHandle normalized, query, key, value, attended, projection, residual,
      expanded;
};

// One unpack/projection/position addition, one final norm, and the ordered
// two norms, six GEMMs, attention, two residuals and GELU per block.
constexpr std::size_t kPatchDispatches = 3;
constexpr std::size_t kBlockDispatches = 12;
constexpr std::size_t kFinalDispatches = 1;

class Recording final : public DispatchBatch {
public:
  using DispatchBatch::DispatchBatch;
  using DispatchBatch::prepared_dispatches;

  void normalize(const TensorHandle &input, const Affine &parameters,
                 const TensorHandle &output, const SiglipVisionGeometry &g) {
    DispatchBatch::normalize(input, parameters.weight, parameters.bias, output,
                             g.norm_epsilon);
  }

  void project(const TensorHandle &input, const Affine &parameters,
               const TensorHandle &output) {
    DispatchBatch::project(input, parameters.weight, &parameters.bias, output);
  }

  void gelu(const TensorHandle &rows) {
    activate(slice(rows), slice(rows), rows.desc().element_count,
             SingleGpuFloat32UnaryKind::GeluPytorchTanh);
  }

  void block(const TensorHandle &input, const BlockParameters &block,
             const TensorHandle &output, const BlockWorkspace &work,
             const SiglipVisionGeometry &g) {
    normalize(input, block.attention_norm, work.normalized, g);
    project(work.normalized, block.query, work.query);
    project(work.normalized, block.key, work.key);
    project(work.normalized, block.value, work.value);
    const std::array operands{slice(work.query), slice(work.key),
                              slice(work.value), slice(work.attended)};
    attend(operands, g.patch_count, g.hidden_width, g.heads);
    project(work.attended, block.attention_output, work.projection);
    add(input, work.projection, work.residual);
    normalize(work.residual, block.mlp_norm, work.normalized, g);
    project(work.normalized, block.mlp_expand, work.expanded);
    gelu(work.expanded);
    project(work.expanded, block.mlp_contract, work.projection);
    add(work.residual, work.projection, output);
  }
};

} // namespace

class VulkanSiglipVisionEncoder::Impl {
public:
  Impl(const SiglipVisionPackage &model, Runtime runtime)
      : runtime(std::move(runtime)), geometry(model.geometry),
        patch_projection(this->runtime, model.patch_projection),
        positions(upload(this->runtime, model.positions.tensor(),
                         model.positions.tensor().desc())),
        final_norm(this->runtime, model.final_norm) {
    blocks.reserve(model.blocks.size());
    for (const auto &block : model.blocks)
      blocks.emplace_back(this->runtime, block);
  }

  Runtime runtime;
  SiglipVisionGeometry geometry;
  Affine patch_projection;
  TensorHandle positions;
  Affine final_norm;
  std::vector<BlockParameters> blocks;
};

class PreparedVulkanSiglipVision::Impl {
public:
  Impl(Runtime runtime, std::size_t dispatch_count,
       std::stop_token cancellation)
      : recording(std::move(runtime), dispatch_count),
        cancellation(cancellation) {}

  ~Impl() {
    if (state == State::Submitted)
      recording.complete();
  }

  enum class State { Prepared, Submitted, Finished };

  Recording recording;
  std::stop_token cancellation;
  std::unique_ptr<PreparedArchitectureSemanticProgram> program;
  std::unique_ptr<ModelExecutionRequestRuntimeController> progression;
  State state = State::Prepared;
};

PreparedVulkanSiglipVision::PreparedVulkanSiglipVision(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

PreparedVulkanSiglipVision::~PreparedVulkanSiglipVision() = default;

bool PreparedVulkanSiglipVision::submit() {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    throw std::logic_error("SigLIP request was already submitted or retired");
  if (impl_->cancellation.stop_requested()) {
    impl_->progression->cancel();
    impl_.reset();
    return false;
  }
  impl_->recording.submit();
  impl_->state = Impl::State::Submitted;
  return true;
}

std::optional<TensorHandle> PreparedVulkanSiglipVision::complete() {
  if (!impl_ || impl_->state != Impl::State::Submitted)
    throw std::logic_error("SigLIP completion requires a submitted request");
  impl_->recording.complete();
  impl_->state = Impl::State::Finished;
  if (impl_->cancellation.stop_requested()) {
    impl_->progression->cancel();
    impl_.reset();
    return std::nullopt;
  }
  impl_->program->start_current_unit(*impl_->progression);
  const auto operation = impl_->progression->get_pending_operation();
  impl_->progression->complete_operation(
      operation.sequence,
      SiglipVisionStageResult{impl_->program->output_bindings().front()});
  impl_->program->complete_prevalidated_program_tail(*impl_->progression);
  return impl_->progression->take_terminal_result().take_output();
}

VulkanSiglipVisionEncoder::VulkanSiglipVisionEncoder(
    const SiglipVisionPackage &model, Runtime runtime) {
  if (!runtime)
    throw std::invalid_argument("SigLIP Vulkan encoder needs a Vulkan runtime");
  impl_ = std::make_shared<Impl>(model, std::move(runtime));
}

VulkanSiglipVisionEncoder::~VulkanSiglipVisionEncoder() = default;

std::unique_ptr<PreparedVulkanSiglipVision>
VulkanSiglipVisionEncoder::prepare(ModelExecutionRequestId request,
                                   const TensorHandle &pixels,
                                   std::stop_token cancellation) const {
  const auto &model = *impl_;
  const auto &g = model.geometry;
  const auto input =
      upload(model.runtime, pixels,
             TensorDesc::f32({g.channels, g.image_size, g.image_size}));
  ModelExecutionUnitSequence sequence(request, model.blocks.size());
  auto prepared = std::make_unique<PreparedVulkanSiglipVision::Impl>(
      model.runtime,
      checked_add(kPatchDispatches + kFinalDispatches,
                  checked_mul(kBlockDispatches, model.blocks.size())),
      cancellation);
  auto &recording = prepared->recording;
  std::vector<PreparedArchitectureSemanticUnit> units;
  units.reserve(sequence.unit_count());
  auto bind_stage = [&](const TensorHandle &previous,
                        const TensorHandle &output) {
    const auto identity = sequence.unit_at(units.size()).identity();
    auto binding = previous.is_valid() ? std::optional(Binding::input(previous))
                                       : std::nullopt;
    auto stage = PreparedSiglipVisionStage::for_physical_completion(
        identity, previous, output);
    units.emplace_back(ModelExecutionUnitTensorBindings{identity,
                                                        std::move(binding),
                                                        stage->output()},
                       stage, make_siglip_vision_stage_task);
  };

  const auto patches = device_tensor(
      model.runtime, TensorDesc::f32({g.patch_count, g.patch_width}));
  const auto projected = BlockWorkspace::matrix(model.runtime, g);
  auto previous = BlockWorkspace::matrix(model.runtime, g);
  recording.set_unit(sequence.unit_at(0).identity());
  recording.unpack(input, patches, g.patch_size);
  recording.project(patches, model.patch_projection, projected);
  recording.add(projected, model.positions, previous);
  bind_stage({}, previous);

  const BlockWorkspace scratch(model.runtime, g);
  for (const auto &block : model.blocks) {
    const auto output = BlockWorkspace::matrix(model.runtime, g);
    recording.set_unit(sequence.unit_at(units.size()).identity());
    recording.block(previous, block, output, scratch, g);
    bind_stage(previous, output);
    previous = output;
  }
  const auto output = BlockWorkspace::matrix(model.runtime, g);
  recording.set_unit(sequence.unit_at(units.size()).identity());
  recording.normalize(previous, model.final_norm, output, g);
  bind_stage(previous, output);

  prepared->program = std::make_unique<PreparedArchitectureSemanticProgram>(
      sequence, std::move(units));
  prepared->progression = prepared->program->take_progression();
  (void)prepared->program->prepare_first_operations(*prepared->progression);
  return std::unique_ptr<PreparedVulkanSiglipVision>(
      new PreparedVulkanSiglipVision(std::move(prepared)));
}

TensorHandle VulkanSiglipVisionTestPeer::execute_block(
    const VulkanSiglipVisionEncoder &encoder, std::size_t index,
    const TensorHandle &input) {
  const auto &model = *encoder.impl_;
  const auto &g = model.geometry;
  const auto output = BlockWorkspace::matrix(model.runtime, g);
  const auto device_input = upload(model.runtime, input, output.desc());
  const BlockWorkspace scratch(model.runtime, g);
  Recording recording(model.runtime, kBlockDispatches);
  recording.set_unit(
      make_layer_unit_identity(ModelExecutionRequestId{1}, index));
  recording.block(device_input, model.blocks.at(index), output, scratch, g);
  recording.submit();
  recording.complete();
  return output;
}

std::span<const TensorHandle>
VulkanSiglipVisionTestPeer::completed_stage_outputs(
    const PreparedVulkanSiglipVision &request) {
  if (!request.impl_ ||
      request.impl_->state != PreparedVulkanSiglipVision::Impl::State::Finished)
    throw std::logic_error(
        "SigLIP stage outputs are unavailable before completion");
  return request.impl_->program->output_bindings();
}

std::span<const PreparedSingleGpuFloat32Dispatch>
VulkanSiglipVisionTestPeer::prepared_dispatches(
    const PreparedVulkanSiglipVision &request) {
  if (!request.impl_ ||
      request.impl_->state != PreparedVulkanSiglipVision::Impl::State::Prepared)
    throw std::logic_error("SigLIP dispatch inventory requires a prepared request");
  return request.impl_->recording.prepared_dispatches();
}

} // namespace vulformer
