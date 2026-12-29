#include "execution/architectures/diffusion_gemma/diffusion_gemma_cpu.hpp"

#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace vulformer::diffusion_gemma {
namespace {

TensorHandle allocate_rows(std::size_t rows, std::size_t width) {
  const auto desc = TensorDesc::f32(
      {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width)});
  return TensorHandle(
      desc,
      TensorStorage::make_host_for_overwrite(
          Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size));
}

void compute_soft_embeddings(const TransformerWeightParameter &weights,
                             std::span<const float> probabilities,
                             const TensorHandle &result, float scale) {
  const auto vocabulary = weights.logical_n();
  const auto hidden = weights.logical_k();
  const auto rows = probabilities.size() / vocabulary;
  auto *output = reinterpret_cast<float *>(result.storage()->host_ptr());
  std::fill_n(output, rows * hidden, 0.0f);
  const auto *floating = weights.float32_binding_if();
  if (!floating && !weights.is_bf16())
    throw std::invalid_argument(
        "DiffusionGemma self-conditioning weight dtype is unsupported");
  const auto *table = floating ? reinterpret_cast<const float *>(
                                     floating->tensor().storage()->host_ptr() +
                                     floating->tensor().offset_bytes())
                               : nullptr;
  // Decode a retained BF16 row once for the whole canvas. The projection
  // uses the transpose of the tied vocabulary output and keeps the original
  // matrix resident, with only one temporary decoded row.
  std::vector<float> decoded(table ? 0 : hidden);
  for (std::size_t token = 0; token < vocabulary; ++token) {
    const auto offset = token * hidden;
    const float *embedding;
    if (table) {
      embedding = table + offset;
    } else {
      const auto &bf16 = weights.bf16_binding();
      for (std::size_t dim = 0; dim < hidden; ++dim)
        decoded[dim] = bf16.value(offset + dim);
      embedding = decoded.data();
    }
    for (std::size_t row = 0; row < rows; ++row) {
      const auto probability = probabilities[row * vocabulary + token];
      auto *row_output = output + row * hidden;
      for (std::size_t dim = 0; dim < hidden; ++dim)
        row_output[dim] += probability * embedding[dim];
    }
  }
  for (std::size_t index = 0; index < rows * hidden; ++index)
    output[index] *= scale;
}

} // namespace

TensorHandle
prepare_cpu_canvas_embeddings(const ModelPackage &model,
                              std::span<const std::int64_t> tokens,
                              std::span<const float> previous_probabilities) {
  if (tokens.size() != model.canvas_length)
    throw std::invalid_argument(
        "DiffusionGemma denoising requires a full canvas");
  const auto &config = model.decoder->config();
  const auto &embedding = model.decoder->global().token_embedding;
  const auto rows = tokens.size();
  const auto hidden = config.hidden_width;
  auto input = allocate_rows(rows, hidden);
  const CpuFloat32DensePrimitiveExecutor executor;
  executor.execute(PreparedCpuFloat32EmbeddingLookup(
      {tokens.begin(), tokens.end()}, embedding,
      ModelExecutionTensorBinding::output(input), config.embedding_scale));

  if (!previous_probabilities.empty()) {
    const auto vocabulary = config.vocabulary_size;
    if (previous_probabilities.size() % vocabulary != 0 ||
        previous_probabilities.size() / vocabulary != rows)
      throw std::invalid_argument(
          "DiffusionGemma self-conditioning shape differs from the canvas");

    const auto &weights = model.self_conditioning;
    const auto soft_embeddings = allocate_rows(rows, hidden);
    const auto combined = allocate_rows(rows, hidden);
    compute_soft_embeddings(embedding, previous_probabilities, soft_embeddings,
                            config.embedding_scale);
    executor.execute(PreparedCpuFloat32RmsNorm(
        ModelExecutionTensorBinding::input(soft_embeddings), weights.pre_norm,
        ModelExecutionTensorBinding::output(combined),
        config.rms_norm_epsilon, RmsNormWeightKind::Direct));
    const auto inner = weights.gate.logical_n();
    const auto gate = allocate_rows(rows, inner);
    const auto up = allocate_rows(rows, inner);
    const auto product = allocate_rows(rows, inner);
    const auto seed = ModelExecutionTensorBinding::input(combined);
    executor.execute(PreparedCpuFloat32LinearProjection(
        seed, weights.gate, std::nullopt,
        ModelExecutionTensorBinding::output(gate)));
    executor.execute(PreparedCpuFloat32LinearProjection(
        seed, weights.up, std::nullopt,
        ModelExecutionTensorBinding::output(up)));
    executor.execute(PreparedCpuFloat32GatedMultiply(
        ModelExecutionTensorBinding::input(gate),
        ModelExecutionTensorBinding::input(up),
        ModelExecutionTensorBinding::output(product),
        CpuGatedActivationKind::GeluPytorchTanh));
    executor.execute(PreparedCpuFloat32LinearProjection(
        ModelExecutionTensorBinding::input(product), weights.down, std::nullopt,
        ModelExecutionTensorBinding::output(soft_embeddings)));
    executor.execute(PreparedCpuFloat32ResidualAdd(
        ModelExecutionTensorBinding::input(input),
        ModelExecutionTensorBinding::input(soft_embeddings),
        ModelExecutionTensorBinding::output(combined)));
    input = combined;
  }
  executor.execute(
      PreparedCpuFloat32RmsNorm(ModelExecutionTensorBinding::input(input),
                                ModelExecutionTensorBinding::output(input),
                                config.rms_norm_epsilon));
  return input;
}

} // namespace vulformer::diffusion_gemma
