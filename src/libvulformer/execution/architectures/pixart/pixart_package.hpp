#pragma once

#include "execution/architectures/common/diffusion_ddim.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace vulformer::pixart {

struct Geometry {
  int sample_size;
  int patch_size;
  int input_channels;
  int output_channels;
  int caption_width;
  int heads;
  int width;
  float norm_epsilon;
  float interpolation_scale;
  bool attention_bias;
};

struct Projection {
  ModelExecutionTensorBinding weight;
  std::optional<ModelExecutionTensorBinding> bias;
};

struct AttentionWeights {
  Projection query, key, value, output;
};

struct BlockWeights {
  ModelExecutionTensorBinding modulation;
  AttentionWeights self, cross;
  Projection expand, contract;
};

inline constexpr int timestep_features = 256;
inline constexpr int block_modulation_parts = 6;
inline constexpr int output_modulation_parts = 2;

// The loader resolves the Diffusers layout into immutable typed weights.
// Dimensions follow the package. The reference revision is test evidence.
class ModelPackage {
public:
  static std::shared_ptr<const ModelPackage>
  load(const std::filesystem::path &directory);

  const Geometry geometry;
  const Projection patch, time_in, time_out, time_modulation;
  const Projection caption_in, caption_out;
  const std::vector<BlockWeights> blocks;
  const ModelExecutionTensorBinding output_modulation;
  const Projection output;

private:
  class Loader;
  explicit ModelPackage(Loader &loader);
};

struct Input {
  int height;
  int width;
  std::vector<float> latent;
  std::vector<float> caption;
  // An empty vector means every context row is visible.
  std::vector<std::int64_t> caption_mask;
};

// The CLI and independent reference test consume the same typed latent and
// encoded-caption archive. Extra arrays in a reference archive are ignored.
Input load_input(const std::filesystem::path &path, const Geometry &geometry);
diffusion::LinearDdimConfig load_scheduler(const std::filesystem::path &path);

} // namespace vulformer::pixart
