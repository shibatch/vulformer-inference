#pragma once

#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/vision/siglip_vision_package.hpp"

#include <memory>

namespace vulformer {

class PreparedSiglipVisionStage;

ModelExecutionTask make_siglip_vision_stage_task(
    std::shared_ptr<const PreparedSiglipVisionStage> stage);

// Accepts one normalized Float32 CHW image. The terminal result contains
// the post-LayerNorm patch sequence in raster order.
std::unique_ptr<PreparedArchitectureSemanticProgram>
prepare_siglip_vision_program(const SiglipVisionPackage &model,
                              ModelExecutionRequestId request,
                              TensorHandle pixels);

} // namespace vulformer
