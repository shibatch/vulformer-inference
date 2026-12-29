#pragma once

#include "execution/architectures/diffusion_gemma/diffusion_gemma_package.hpp"

#include <cstdint>
#include <span>

namespace vulformer::diffusion_gemma {

TensorHandle prepare_cpu_canvas_embeddings(
    const ModelPackage &model, std::span<const std::int64_t> tokens,
    std::span<const float> previous_probabilities = {});

} // namespace vulformer::diffusion_gemma
