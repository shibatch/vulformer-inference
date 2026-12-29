#pragma once

#include "execution/architectures/diffusion_gemma/diffusion_gemma_sampling.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>

namespace vulformer::diffusion_gemma {

struct SelfConditioningWeights {
  ModelExecutionTensorBinding pre_norm;
  TransformerWeightParameter gate;
  TransformerWeightParameter up;
  TransformerWeightParameter down;
};

// Encoder and decoder use the same immutable source allocations. Separate
// common execution identities distinguish their layer scalar bindings.
struct ModelPackage {
  std::size_t canvas_length;
  std::shared_ptr<const DenseTransformerExecutionModel> encoder;
  std::shared_ptr<const DenseTransformerExecutionModel> decoder;
  SelfConditioningWeights self_conditioning;
  CanvasSamplingPolicy sampling;
  std::vector<std::int64_t> eos_tokens;

  const TransformerExecutionConfig &config() const { return encoder->config(); }
  ModelInstanceAuthority model_instance() const noexcept {
    return encoder->model_instance();
  }
  ActivationStorageMode activation_storage() const noexcept {
    return encoder->activation_storage();
  }
};

ModelPackage load_model_package(const std::filesystem::path &root);

} // namespace vulformer::diffusion_gemma
