#include "execution/architectures/vision/gemma4_unified_vision.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;

TensorHandle host_matrix(TensorDesc desc) {
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  return {desc, std::move(storage), 0, desc.byte_size};
}

const float *read(const TensorHandle &tensor) {
  return reinterpret_cast<const float *>(
      std::as_const(*tensor.storage()).host_ptr() + tensor.offset_bytes());
}

float *write(const TensorHandle &tensor) {
  return reinterpret_cast<float *>(tensor.storage()->host_ptr() +
                                   tensor.offset_bytes());
}

void normalize(const CpuFloat32DensePrimitiveExecutor &cpu,
               const TensorHandle &input,
               const Gemma4UnifiedVisionAffine &affine,
               const TensorHandle &output) {
  cpu.execute(PreparedCpuFloat32LayerNorm(
      Binding::input(input), affine.weight, affine.bias,
      Binding::output(output),
      Gemma4UnifiedImageGeometry::affine_norm_epsilon));
}

} // namespace

std::int64_t
Gemma4UnifiedImageGeometry::validate_pixels(const TensorHandle &pixels) const {
  const auto &shape = pixels.desc().shape;
  const auto input = Binding::input(pixels);
  input.validate();
  if (shape.size() != 3 || shape[0] != channels || shape[1] <= 0 ||
      shape[2] <= 0 || shape[1] % patch_side != 0 ||
      shape[2] % patch_side != 0 ||
      !is_local_host_pageable_float32_binding(
          input, ModelExecutionTensorBindingRole::Input, pixels.desc()))
    throw std::invalid_argument(
        "Gemma 4 Unified image must be a grid-aligned RGB Float32 tensor");

  const auto grid_rows = shape[1] / patch_side;
  const auto grid_columns = shape[2] / patch_side;
  if (grid_rows > position_count || grid_columns > position_count)
    throw std::invalid_argument(
        "Gemma 4 Unified image exceeds the position table");

  const auto *source = read(pixels);
  if (!std::all_of(
          source, source + pixels.desc().element_count, [](float value) {
            return std::isfinite(value) && value >= 0.0f && value <= 1.0f;
          }))
    throw std::invalid_argument(
        "Gemma 4 Unified image pixels must be in [0,1]");

  // Both grid dimensions divide the validated RGB tensor extents, so their
  // product fits within its already checked element count.
  return grid_rows * grid_columns;
}

TensorHandle
project_gemma4_unified_image_cpu(const Gemma4UnifiedVisionPackage &model,
                                 const TensorHandle &pixels) {
  const auto &g = model.geometry;
  const auto rows = g.validate_pixels(pixels);
  const auto &shape = pixels.desc().shape;
  const auto grid_rows = shape[1] / g.patch_side;
  const auto grid_columns = shape[2] / g.patch_side;
  const auto *source = read(pixels);
  const auto gemm_rows = checked::try_narrow<int>(rows);
  if (!gemm_rows)
    throw std::invalid_argument("Gemma 4 Unified image has too many patches");
  auto patches = host_matrix(TensorDesc::f32({rows, g.patch_width}));
  auto normalized_patches = host_matrix(patches.desc());
  auto hidden = host_matrix(TensorDesc::f32({rows, g.hidden_width}));
  auto normalized = host_matrix(hidden.desc());
  auto result = host_matrix(TensorDesc::f32({rows, g.output_width}));

  auto *patch_out = write(patches);
  const auto height = shape[1];
  const auto width = shape[2];
  for (std::int64_t py = 0; py < grid_rows; ++py) {
    for (std::int64_t px = 0; px < grid_columns; ++px) {
      for (std::int64_t channel = 0; channel < g.channels; ++channel) {
        for (std::int64_t y = 0; y < g.patch_side; ++y) {
          const auto offset =
              (channel * height + py * g.patch_side + y) * width +
              px * g.patch_side;
          std::copy_n(source + offset, g.patch_side, patch_out);
          patch_out += g.patch_side;
        }
      }
    }
  }

  const CpuFloat32DensePrimitiveExecutor cpu;
  normalize(cpu, patches, model.input_norm, normalized_patches);
  const auto patch_projection = prepare_transformer_cpu_gemm(
      TransformerWeightParameter(model.patch_projection.weight),
      model.patch_projection.bias, "Gemma 4 Unified patch projection");
  patch_projection.execute(
      {write(hidden), read(normalized_patches), gemm_rows.value()});
  normalize(cpu, hidden, model.patch_norm, normalized);

  const auto *positions = read(model.positions.tensor());
  auto *values = write(normalized);
  const auto *x_positions = positions;
  const auto *y_positions = positions + g.position_count * g.hidden_width;
  for (std::int64_t y = 0; y < grid_rows; ++y) {
    const auto *y_position = y_positions + y * g.hidden_width;
    for (std::int64_t x = 0; x < grid_columns; ++x) {
      const auto *x_position = x_positions + x * g.hidden_width;
      for (std::int64_t column = 0; column < g.hidden_width; ++column)
        values[column] =
            values[column] + x_position[column] + y_position[column];
      values += g.hidden_width;
    }
  }

  normalize(cpu, normalized, model.position_norm, hidden);
  cpu.execute(PreparedCpuFloat32RmsNorm(Binding::input(hidden),
                                        Binding::output(normalized),
                                        g.projection_norm_epsilon));
  auto *projection_input = write(normalized);
  std::transform(
      projection_input, projection_input + normalized.desc().element_count,
      projection_input, [](float value) {
        return cpu_bfloat16_to_float32(cpu_float32_to_bfloat16_rne(value));
      });
  const auto output_projection = prepare_transformer_cpu_gemm(
      TransformerWeightParameter(model.output_projection),
      "Gemma 4 Unified output projection");
  output_projection.execute(
      {write(result), projection_input, gemm_rows.value()});
  return result;
}

} // namespace vulformer
