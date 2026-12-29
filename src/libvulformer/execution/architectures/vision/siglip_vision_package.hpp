#pragma once

#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vulformer {

struct SiglipVisionGeometry {
  std::int64_t image_size;
  std::int64_t patch_size;
  std::int64_t channels;
  std::int64_t patches_per_side;
  std::int64_t patch_count;
  std::int64_t patch_width;
  std::int64_t hidden_width;
  std::int64_t mlp_width;
  std::int64_t heads;
  float norm_epsilon;
};

struct SiglipVisionAffine {
  ModelExecutionTensorBinding weight;
  ModelExecutionTensorBinding bias;
};

struct SiglipVisionBlockParameters {
  SiglipVisionAffine attention_norm;
  SiglipVisionAffine query;
  SiglipVisionAffine key;
  SiglipVisionAffine value;
  SiglipVisionAffine attention_output;
  SiglipVisionAffine mlp_norm;
  SiglipVisionAffine mlp_expand;
  SiglipVisionAffine mlp_contract;
};

// Immutable encoder parameters. Archive identity belongs to numerical evidence,
// while the loader accepts every package with the supported vision structure.
class SiglipVisionPackage {
public:
  const SiglipVisionGeometry geometry;
  const SiglipVisionAffine patch_projection;
  const ModelExecutionTensorBinding positions;
  const std::vector<SiglipVisionBlockParameters> blocks;
  const SiglipVisionAffine final_norm;

private:
  SiglipVisionPackage(SiglipVisionGeometry geometry,
                      SiglipVisionAffine patch_projection,
                      ModelExecutionTensorBinding positions,
                      std::vector<SiglipVisionBlockParameters> blocks,
                      SiglipVisionAffine final_norm);
  friend std::shared_ptr<const SiglipVisionPackage>
  load_gemma3_siglip_vision_package(const std::string &model_directory);
};

std::shared_ptr<const SiglipVisionPackage>
load_gemma3_siglip_vision_package(const std::string &model_directory);

} // namespace vulformer
