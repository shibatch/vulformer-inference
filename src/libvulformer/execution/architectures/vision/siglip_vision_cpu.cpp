#include "execution/architectures/vision/siglip_vision_cpu.hpp"

#include "core/process_fatal.hpp"
#include "execution/architectures/common/operation_driver.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"
#include "execution/request_progression/model_execution_unit_sequence.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;

TensorHandle allocate_matrix(std::int64_t rows, std::int64_t width) {
  const auto desc = TensorDesc::f32({rows, width});
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  return TensorHandle(desc, std::move(storage), 0, desc.byte_size);
}

const float *read(const TensorHandle &tensor) noexcept {
  return reinterpret_cast<const float *>(
      std::as_const(*tensor.storage()).host_ptr() + tensor.offset_bytes());
}

float *write(const TensorHandle &tensor) noexcept {
  return reinterpret_cast<float *>(tensor.storage()->host_ptr() +
                                   tensor.offset_bytes());
}

PreparedCpuFloat32LinearProjection project(const TensorHandle &input,
                                           const SiglipVisionAffine &parameters,
                                           const TensorHandle &output) {
  return {Binding::input(input), TransformerWeightParameter(parameters.weight),
          parameters.bias, Binding::output(output)};
}

PreparedCpuFloat32LayerNorm normalize(const TensorHandle &input,
                                      const SiglipVisionAffine &parameters,
                                      const TensorHandle &output,
                                      float epsilon) {
  return {Binding::input(input), parameters.weight, parameters.bias,
          Binding::output(output), epsilon};
}

struct PatchEmbedding {
  PatchEmbedding(const SiglipVisionPackage &model, TensorHandle pixels,
                 const TensorHandle &output)
      : pixels(std::move(pixels)), geometry(model.geometry),
        patch_rows(allocate_matrix(geometry.patch_count, geometry.patch_width)),
        projected(allocate_matrix(geometry.patch_count, geometry.hidden_width)),
        projection(project(patch_rows, model.patch_projection, projected)),
        add_position(Binding::input(projected),
                     Binding::input(model.positions.tensor()),
                     Binding::output(output)) {}

  void run(const CpuFloat32DensePrimitiveExecutor &cpu) const noexcept {
    const auto size = static_cast<std::size_t>(geometry.image_size);
    const auto patch = static_cast<std::size_t>(geometry.patch_size);
    const auto grid = static_cast<std::size_t>(geometry.patches_per_side);
    const auto channels = static_cast<std::size_t>(geometry.channels);
    const auto *source = read(pixels);
    auto *out = write(patch_rows);
    for (std::size_t py = 0; py < grid; ++py) {
      for (std::size_t px = 0; px < grid; ++px) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
          for (std::size_t y = 0; y < patch; ++y) {
            const auto offset =
                ((channel * size + py * patch + y) * size) + px * patch;
            std::copy_n(source + offset, patch, out);
            out += patch;
          }
        }
      }
    }
    cpu.execute(projection);
    cpu.execute(add_position);
  }

  TensorHandle pixels;
  SiglipVisionGeometry geometry;
  TensorHandle patch_rows;
  TensorHandle projected;
  PreparedCpuFloat32LinearProjection projection;
  PreparedCpuFloat32ResidualAdd add_position;
};

struct EncoderBlock {
  EncoderBlock(const SiglipVisionGeometry &g,
               const SiglipVisionBlockParameters &p, const TensorHandle &input,
               const TensorHandle &output,
               const SiglipVisionBlockWorkspace &work)
      : normalized_attention(normalize(input, p.attention_norm, work.normalized,
                                       g.norm_epsilon)),
        query(project(work.normalized, p.query, work.query)),
        key(project(work.normalized, p.key, work.key)),
        value(project(work.normalized, p.value, work.value)),
        attention(Binding::input(work.query), Binding::input(work.key),
                  Binding::input(work.value), Binding::output(work.attended),
                  static_cast<std::size_t>(g.heads)),
        attention_projection(project(work.attended, p.attention_output,
                                     work.attention_projection)),
        attention_add(Binding::input(input),
                      Binding::input(work.attention_projection),
                      Binding::output(work.attention_residual)),
        normalized_mlp(normalize(work.attention_residual, p.mlp_norm,
                                 work.normalized, g.norm_epsilon)),
        expand(project(work.normalized, p.mlp_expand, work.expanded)),
        contract(project(work.expanded, p.mlp_contract, work.mlp_projection)),
        mlp_add(Binding::input(work.attention_residual),
                Binding::input(work.mlp_projection), Binding::output(output)),
        expanded(work.expanded) {}

  void run(const CpuFloat32DensePrimitiveExecutor &cpu) const noexcept {
    cpu.execute(normalized_attention);
    cpu.execute(query);
    cpu.execute(key);
    cpu.execute(value);
    cpu.execute(attention);
    cpu.execute(attention_projection);
    cpu.execute(attention_add);
    cpu.execute(normalized_mlp);
    cpu.execute(expand);
    auto *rows = write(expanded);
    std::transform(rows, rows + expanded.desc().element_count, rows,
                   cpu_float32_gelu_pytorch_tanh);
    cpu.execute(contract);
    cpu.execute(mlp_add);
  }

  PreparedCpuFloat32LayerNorm normalized_attention;
  PreparedCpuFloat32LinearProjection query;
  PreparedCpuFloat32LinearProjection key;
  PreparedCpuFloat32LinearProjection value;
  PreparedCpuFloat32BidirectionalAttention attention;
  PreparedCpuFloat32LinearProjection attention_projection;
  PreparedCpuFloat32ResidualAdd attention_add;
  PreparedCpuFloat32LayerNorm normalized_mlp;
  PreparedCpuFloat32LinearProjection expand;
  PreparedCpuFloat32LinearProjection contract;
  PreparedCpuFloat32ResidualAdd mlp_add;
  TensorHandle expanded;
};

struct PhysicalOutput {
  void run(const CpuFloat32DensePrimitiveExecutor &) const noexcept {
    process_fatal_invariant("SigLIP physical stage requires covering completion");
  }
};

void execute_siglip_vision_stage(
    ModelExecutionUnitController &controller,
    const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<SiglipVisionStageRequest>(operation.payload);
  if (!request.prepared)
    process_fatal_invariant("Missing prepared SigLIP stage");
  try {
    request.prepared->validate_against(controller.bindings());
  } catch (...) {
    process_fatal_current_exception("SigLIP stage execution authority", {});
  }
  request.prepared->execute();
  controller.complete_operation(
      operation.sequence,
      SiglipVisionStageResult{request.prepared->output().tensor()});
}

} // namespace

SiglipVisionBlockWorkspace::SiglipVisionBlockWorkspace(
    const SiglipVisionGeometry &g)
    : normalized(allocate_matrix(g.patch_count, g.hidden_width)),
      query(allocate_matrix(g.patch_count, g.hidden_width)),
      key(allocate_matrix(g.patch_count, g.hidden_width)),
      value(allocate_matrix(g.patch_count, g.hidden_width)),
      attended(allocate_matrix(g.patch_count, g.hidden_width)),
      attention_projection(allocate_matrix(g.patch_count, g.hidden_width)),
      attention_residual(allocate_matrix(g.patch_count, g.hidden_width)),
      expanded(allocate_matrix(g.patch_count, g.mlp_width)),
      mlp_projection(allocate_matrix(g.patch_count, g.hidden_width)) {}

class PreparedSiglipVisionStage::Impl {
public:
  template <class Operation, class... Args>
  Impl(ModelExecutionUnitIdentity identity, TensorHandle input,
       TensorHandle output, std::in_place_type_t<Operation> kind,
       Args &&...args)
      : identity(identity), input(std::move(input)),
        output(Binding::output(output)),
        operation(kind, std::forward<Args>(args)...) {}

  ModelExecutionUnitIdentity identity;
  TensorHandle input;
  Binding output;
  std::variant<PatchEmbedding, EncoderBlock, PreparedCpuFloat32LayerNorm,
               PhysicalOutput>
      operation;
};

PreparedSiglipVisionStage::PreparedSiglipVisionStage(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

PreparedSiglipVisionStage::~PreparedSiglipVisionStage() = default;

std::shared_ptr<const PreparedSiglipVisionStage>
PreparedSiglipVisionStage::for_physical_completion(
    ModelExecutionUnitIdentity identity, TensorHandle input, TensorHandle output) {
  auto impl = std::make_unique<Impl>(
      identity, std::move(input), std::move(output),
      std::in_place_type<PhysicalOutput>);
  return std::shared_ptr<const PreparedSiglipVisionStage>(
      new PreparedSiglipVisionStage(std::move(impl)));
}

std::shared_ptr<const PreparedSiglipVisionStage>
PreparedSiglipVisionStage::patches(const SiglipVisionPackage &model,
                                   ModelExecutionRequestId request,
                                   TensorHandle pixels) {
  const auto &g = model.geometry;
  const std::array expected{g.channels, g.image_size, g.image_size};
  validate_cpu_activation_binding(Binding::input(pixels),
                                  ModelExecutionTensorBindingRole::Input,
                                  ActivationStorageMode::Float32, expected,
                                  "SigLIP needs Float32 CHW pixels");
  const auto &desc = pixels.desc();
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), read(pixels), desc.byte_size);
  TensorHandle snapshot(desc, std::move(storage), 0, desc.byte_size);
  const auto output = allocate_matrix(g.patch_count, g.hidden_width);
  auto impl = std::make_unique<Impl>(
      make_embedding_unit_identity(request), TensorHandle{}, output,
      std::in_place_type<PatchEmbedding>, model, std::move(snapshot), output);
  return std::shared_ptr<const PreparedSiglipVisionStage>(
      new PreparedSiglipVisionStage(std::move(impl)));
}

std::shared_ptr<const PreparedSiglipVisionStage>
PreparedSiglipVisionStage::block(const SiglipVisionPackage &model,
                                 ModelExecutionRequestId request,
                                 std::size_t index, TensorHandle input,
                                 const SiglipVisionBlockWorkspace &workspace) {
  const auto &g = model.geometry;
  const auto output = allocate_matrix(g.patch_count, g.hidden_width);
  auto impl = std::make_unique<Impl>(
      make_layer_unit_identity(request, index), input, output,
      std::in_place_type<EncoderBlock>, model.geometry, model.blocks.at(index),
      input, output, workspace);
  return std::shared_ptr<const PreparedSiglipVisionStage>(
      new PreparedSiglipVisionStage(std::move(impl)));
}

std::shared_ptr<const PreparedSiglipVisionStage>
PreparedSiglipVisionStage::final_norm(const SiglipVisionPackage &model,
                                      ModelExecutionRequestId request,
                                      TensorHandle input) {
  const auto &g = model.geometry;
  const auto output = allocate_matrix(g.patch_count, g.hidden_width);
  auto impl = std::make_unique<Impl>(
      make_finalization_unit_identity(request, model.blocks.size()), input,
      output, std::in_place_type<PreparedCpuFloat32LayerNorm>,
      Binding::input(input), model.final_norm.weight, model.final_norm.bias,
      Binding::output(output), model.geometry.norm_epsilon);
  return std::shared_ptr<const PreparedSiglipVisionStage>(
      new PreparedSiglipVisionStage(std::move(impl)));
}

const ModelExecutionTensorBinding &
PreparedSiglipVisionStage::output() const noexcept {
  return impl_->output;
}

void PreparedSiglipVisionStage::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  bindings.validate();
  const bool embedding = impl_->identity.unit_index == 0;
  if (bindings.unit_identity() != impl_->identity ||
      !same_model_execution_tensor_view(bindings.output().tensor(),
                                        impl_->output.tensor()) ||
      (embedding ? bool(bindings.input())
                 : !bindings.input() ||
                       !same_model_execution_tensor_view(
                           bindings.input()->tensor(), impl_->input)))
    throw std::invalid_argument("SigLIP stage tensor authority mismatch");
}

void PreparedSiglipVisionStage::execute() const noexcept {
  const CpuFloat32DensePrimitiveExecutor cpu;
  std::visit(
      [&](const auto &operation) {
        if constexpr (std::is_same_v<std::decay_t<decltype(operation)>,
                                     PreparedCpuFloat32LayerNorm>)
          cpu.execute(operation);
        else
          operation.run(cpu);
      },
      impl_->operation);
}

void register_siglip_vision_operation_executor(
    OperationRegistry &registry) noexcept {
  registry.register_executor(OperationKind::SiglipVisionStage,
                             execute_siglip_vision_stage);
}

} // namespace vulformer
