#include "execution/architectures/vision/siglip_vision_package.hpp"

#include "core/checked/checked.hpp"
#include "format/safetensors/safetensors.hpp"
#include "model/hf/hf_model.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;

std::int64_t dimension(const Json &config, const char *key) {
  const auto &value = config.at(key);
  if (!value.is_number_integer())
    throw std::invalid_argument(
        std::string("SigLIP dimension is not an integer: ") + key);
  const auto result =
      value.is_number_unsigned()
          ? checked::try_narrow<std::int64_t>(value.get<std::uint64_t>())
          : checked::try_narrow<std::int64_t>(value.get<std::int64_t>());
  if (!result || result.value() <= 0)
    throw std::invalid_argument(std::string("Invalid SigLIP dimension: ") +
                                key);
  return result.value();
}

std::int64_t extent_product(std::int64_t left, std::int64_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument("SigLIP tensor extent overflows");
  return result.value();
}

SiglipVisionGeometry geometry(const Json &config) {
  const auto image_size = dimension(config, "image_size");
  const auto patch_size = dimension(config, "patch_size");
  const auto channels = dimension(config, "num_channels");
  const auto patches_per_side = image_size / patch_size;
  const auto hidden_width = dimension(config, "hidden_size");
  const auto mlp_width = dimension(config, "intermediate_size");
  const auto heads = dimension(config, "num_attention_heads");
  const auto epsilon = config.at("layer_norm_eps").get<float>();
  if (image_size % patch_size != 0 || hidden_width % heads != 0 ||
      !std::isfinite(epsilon) || epsilon <= 0)
    throw std::invalid_argument(
        "Invalid SigLIP patch, head or LayerNorm geometry");
  return {image_size,
          patch_size,
          channels,
          patches_per_side,
          extent_product(patches_per_side, patches_per_side),
          extent_product(channels, extent_product(patch_size, patch_size)),
          hidden_width,
          mlp_width,
          heads,
          epsilon};
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      const Shape &source_shape, Shape shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::invalid_argument("Missing SigLIP tensor: " + name);
  if (info.shape !=
          std::vector<std::size_t>(source_shape.begin(), source_shape.end()) ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::invalid_argument("Unsupported SigLIP tensor shape or dtype: " +
                                name);
  auto desc = TensorDesc::f32(std::move(shape));
  const auto expected_bytes = checked::try_multiply(
      desc.byte_size / sizeof(float), safetensors::element_bytes(info.dtype));
  std::vector<std::uint8_t> bytes;
  if (!expected_bytes || !reader.read_tensor_data(name, bytes) ||
      bytes.size() != expected_bytes.value())
    throw std::invalid_argument("Unreadable SigLIP tensor: " + name);
  auto values = std::make_shared<std::vector<float>>(
      HFModel::to_float32(bytes, info.dtype));
  auto storage = TensorStorage::make_host_read_only_external_view(
      Place::local_cpu(), TensorMemoryKind::HostPageable, values,
      reinterpret_cast<const std::byte *>(values->data()), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      const Shape &shape) {
  return parameter(reader, name, shape, shape);
}

SiglipVisionAffine affine(HFModel &reader, const std::string &prefix,
                          const Shape &weight_shape) {
  return {parameter(reader, prefix + ".weight", weight_shape),
          parameter(reader, prefix + ".bias", {weight_shape.front()})};
}

SiglipVisionBlockParameters load_block(HFModel &reader, std::int64_t index,
                                       const SiglipVisionGeometry &g) {
  const std::string prefix =
      "vision_tower.encoder.layers." + std::to_string(index);
  const Shape attention{g.hidden_width, g.hidden_width};
  return {affine(reader, prefix + ".layer_norm1", {g.hidden_width}),
          affine(reader, prefix + ".self_attn.q_proj", attention),
          affine(reader, prefix + ".self_attn.k_proj", attention),
          affine(reader, prefix + ".self_attn.v_proj", attention),
          affine(reader, prefix + ".self_attn.out_proj", attention),
          affine(reader, prefix + ".layer_norm2", {g.hidden_width}),
          affine(reader, prefix + ".mlp.fc1", {g.mlp_width, g.hidden_width}),
          affine(reader, prefix + ".mlp.fc2", {g.hidden_width, g.mlp_width})};
}

} // namespace

SiglipVisionPackage::SiglipVisionPackage(
    SiglipVisionGeometry geometry, SiglipVisionAffine patch_projection,
    ModelExecutionTensorBinding positions,
    std::vector<SiglipVisionBlockParameters> blocks,
    SiglipVisionAffine final_norm)
    : geometry(geometry), patch_projection(std::move(patch_projection)),
      positions(std::move(positions)), blocks(std::move(blocks)),
      final_norm(std::move(final_norm)) {}

std::shared_ptr<const SiglipVisionPackage>
load_gemma3_siglip_vision_package(const std::string &model_directory) {
  HFModel reader;
  if (!reader.load_config(model_directory))
    throw std::invalid_argument(
        "Cannot read Gemma 3 vision model configuration");
  const auto &config = reader.get_config();
  const auto &vision = config.at("vision_config");
  if (config.value("model_type", "") != "gemma3" ||
      vision.value("model_type", "") != "siglip_vision_model" ||
      vision.value("hidden_act", "") != "gelu_pytorch_tanh")
    throw std::invalid_argument("Unsupported Gemma 3 SigLIP configuration");
  const auto g = geometry(vision);
  const auto layers = dimension(vision, "num_hidden_layers");
  if (!reader.load_tensor_metadata(model_directory))
    throw std::invalid_argument("Cannot read Gemma 3 vision tensor metadata");

  const std::string patch = "vision_tower.embeddings.patch_embedding";
  auto patch_projection = SiglipVisionAffine{
      parameter(reader, patch + ".weight",
                {g.hidden_width, g.channels, g.patch_size, g.patch_size},
                {g.hidden_width, g.patch_width}),
      parameter(reader, patch + ".bias", {g.hidden_width})};
  auto positions =
      parameter(reader, "vision_tower.embeddings.position_embedding.weight",
                {g.patch_count, g.hidden_width});
  std::vector<SiglipVisionBlockParameters> blocks;
  // Build only from actual source tensors. A malformed layer count fails at
  // the first absent block before allocating storage based on its full value.
  for (std::int64_t index = 0; index < layers; ++index)
    blocks.push_back(load_block(reader, index, g));
  auto final_norm =
      affine(reader, "vision_tower.post_layernorm", {g.hidden_width});
  return std::shared_ptr<const SiglipVisionPackage>(new SiglipVisionPackage(
      g, std::move(patch_projection), std::move(positions), std::move(blocks),
      std::move(final_norm)));
}

} // namespace vulformer
