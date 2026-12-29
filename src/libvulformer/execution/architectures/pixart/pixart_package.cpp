#include "execution/architectures/pixart/pixart_package.hpp"

#include "core/checked/checked.hpp"
#include "io/file/file_io.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vulformer::pixart {
namespace {

using Shape = std::vector<std::size_t>;
using Json = nlohmann::json;

int integer(const Json &value, const char *name) {
  const auto result = value.is_number_unsigned()
                          ? checked::try_narrow<int>(value.get<std::uint64_t>())
                      : value.is_number_integer()
                          ? checked::try_narrow<int>(value.get<std::int64_t>())
                          : checked::Result<int>::failure();
  if (!result)
    throw std::invalid_argument(std::string("Invalid PixArt integer: ") + name);
  return result.value();
}

int positive(const Json &config, const char *name) {
  const int value = integer(config.at(name), name);
  if (value <= 0)
    throw std::invalid_argument(std::string("Invalid PixArt dimension: ") +
                                name);
  return value;
}

int product(int left, int right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument("PixArt matrix dimension overflows");
  return result.value();
}

Geometry read_geometry(const Json &j) {
  if (j.value("_class_name", "PixArtTransformer2DModel") !=
          "PixArtTransformer2DModel" ||
      j.value("activation_fn", "gelu-approximate") != "gelu-approximate" ||
      j.value("norm_type", "ada_norm_single") != "ada_norm_single" ||
      j.value("attention_type", "default") != "default" ||
      j.value("norm_elementwise_affine", false))
    throw std::invalid_argument("Unsupported PixArt block configuration");

  const int sample_size = positive(j, "sample_size");
  const auto additional = j.value("use_additional_conditions", Json());
  if ((additional.is_null() && sample_size == 128) ||
      (!additional.is_null() && additional.get<bool>()))
    throw std::invalid_argument(
        "PixArt resolution/aspect conditioning requires additional inputs");

  const int heads = positive(j, "num_attention_heads");
  const int width = product(heads, positive(j, "attention_head_dim"));
  const int patch = positive(j, "patch_size");
  const int channels = positive(j, "in_channels");
  const auto outputs = j.value("out_channels", Json());
  const int output_channels =
      outputs.is_null() ? channels : integer(outputs, "out_channels");
  const float epsilon = j.value("norm_eps", 1.0e-6f);
  const auto scale = j.value("interpolation_scale", Json());
  const float interpolation =
      scale.is_null() ? std::max(sample_size / 64, 1) : scale.get<float>();
  // Each spatial axis owns a complete sine and cosine pair per frequency.
  if (sample_size < patch || width % 4 != 0 || output_channels <= 0 ||
      positive(j, "cross_attention_dim") != width ||
      !(epsilon > 0 && std::isfinite(epsilon)) ||
      !(interpolation > 0 && std::isfinite(interpolation)))
    throw std::invalid_argument(
        "Invalid PixArt patch, attention or normalization geometry");
  product(block_modulation_parts, width);
  const int patch_area = product(patch, patch);
  product(channels, patch_area);
  product(output_channels, patch_area);
  return {sample_size,
          patch,
          channels,
          output_channels,
          positive(j, "caption_channels"),
          heads,
          width,
          epsilon,
          interpolation,
          j.value("attention_bias", false)};
}

void open_archive(HFModel &archive, const std::filesystem::path &path) {
  auto stream = std::make_shared<std::ifstream>(path, std::ios::binary);
  if (!*stream)
    throw std::invalid_argument("Cannot open PixArt tensor file " +
                                path.string());
  archive.load_single_tensor_metadata_stream(std::move(stream),
                                             path.filename().string());
}

HFModel::TensorInfo tensor_info(const HFModel &archive, const std::string &name,
                                std::string_view dtype) {
  HFModel::TensorInfo info;
  if (!archive.get_tensor_info(name, info) || info.dtype != dtype)
    throw std::invalid_argument("Missing PixArt tensor or unexpected dtype: " +
                                name);
  return info;
}

std::vector<std::uint8_t> tensor_bytes(HFModel &archive,
                                       const std::string &name) {
  std::vector<std::uint8_t> bytes;
  if (!archive.read_tensor_data(name, bytes))
    throw std::invalid_argument("Cannot read PixArt tensor " + name);
  return bytes;
}

std::vector<float> read_float(HFModel &archive, const std::string &name) {
  return HFModel::to_float32(tensor_bytes(archive, name), "F32");
}

int extent(std::size_t value) {
  const auto result = checked::try_narrow<int>(value);
  if (!result || result.value() == 0)
    throw std::invalid_argument("Invalid PixArt extent");
  return result.value();
}

} // namespace

// Parameter names and the patch projection's stored rank belong to the
// package loader. The CPU executor consumes flattened matrices.
class ModelPackage::Loader {
public:
  explicit Loader(const std::filesystem::path &directory) {
    reader.load_config(directory.string());
    geometry = read_geometry(reader.get_config());
    open_archive(reader, directory / "diffusion_pytorch_model.safetensors");
  }

  ModelExecutionTensorBinding parameter(const std::string &name,
                                        const Shape &source_shape,
                                        std::vector<std::int64_t> shape) {
    if (tensor_info(reader, name, "F32").shape != source_shape)
      throw std::invalid_argument("Unexpected PixArt tensor shape: " + name);
    const auto desc = TensorDesc::f32(std::move(shape));
    auto owner = std::make_shared<std::vector<float>>(read_float(reader, name));
    auto storage = TensorStorage::make_host_read_only_external_view(
        Place::local_cpu(), TensorMemoryKind::HostPageable, owner,
        reinterpret_cast<const std::byte *>(owner->data()), desc.byte_size);
    return ModelExecutionTensorBinding::parameter(
        TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
  }

  Projection linear(const std::string &name, int in, int out,
                    bool bias = true) {
    const auto rows = static_cast<std::size_t>(out);
    auto weight = parameter(name + ".weight",
                            {rows, static_cast<std::size_t>(in)}, {out, in});
    return {std::move(weight),
            bias ? std::optional(parameter(name + ".bias", {rows}, {out}))
                 : std::nullopt};
  }

  Projection patch_projection() {
    const auto &g = geometry;
    const auto out = static_cast<std::size_t>(g.width);
    const auto patch = static_cast<std::size_t>(g.patch_size);
    return {parameter(
                "pos_embed.proj.weight",
                {out, static_cast<std::size_t>(g.input_channels), patch, patch},
                {g.width, g.input_channels * g.patch_size * g.patch_size}),
            parameter("pos_embed.proj.bias", {out}, {g.width})};
  }

  AttentionWeights attention(const std::string &name) {
    const int width = geometry.width;
    return {linear(name + ".to_q", width, width, geometry.attention_bias),
            linear(name + ".to_k", width, width, geometry.attention_bias),
            linear(name + ".to_v", width, width, geometry.attention_bias),
            linear(name + ".to_out.0", width, width)};
  }

  std::vector<BlockWeights> blocks() {
    const int count = positive(reader.get_config(), "num_layers");
    const int width = geometry.width;
    constexpr int expansion = 4;
    const int expanded = product(width, expansion);
    std::vector<BlockWeights> result;
    // Validate the first real source tensor of each block before growing the
    // model inventory. The configured count alone does not allocate weights.
    for (int i = 0; i < count; ++i) {
      const auto name = "transformer_blocks." + std::to_string(i);
      result.push_back({
          modulation(name + ".scale_shift_table", block_modulation_parts),
          attention(name + ".attn1"),
          attention(name + ".attn2"),
          linear(name + ".ff.net.0.proj", width, expanded),
          linear(name + ".ff.net.2", expanded, width),
      });
    }
    return result;
  }

  ModelExecutionTensorBinding modulation(const std::string &name, int parts) {
    return parameter(name,
                     {static_cast<std::size_t>(parts),
                      static_cast<std::size_t>(geometry.width)},
                     {parts, geometry.width});
  }

  Geometry geometry;

private:
  HFModel reader;
};

ModelPackage::ModelPackage(Loader &loader)
    : geometry(loader.geometry), patch(loader.patch_projection()),
      time_in(loader.linear("adaln_single.emb.timestep_embedder.linear_1",
                            timestep_features, geometry.width)),
      time_out(loader.linear("adaln_single.emb.timestep_embedder.linear_2",
                             geometry.width, geometry.width)),
      time_modulation(loader.linear("adaln_single.linear", geometry.width,
                                    block_modulation_parts * geometry.width)),
      caption_in(loader.linear("caption_projection.linear_1",
                               geometry.caption_width, geometry.width)),
      caption_out(loader.linear("caption_projection.linear_2", geometry.width,
                                geometry.width)),
      blocks(loader.blocks()),
      output_modulation(
          loader.modulation("scale_shift_table", output_modulation_parts)),
      output(loader.linear("proj_out", geometry.width,
                           geometry.patch_size * geometry.patch_size *
                               geometry.output_channels)) {}

std::shared_ptr<const ModelPackage>
ModelPackage::load(const std::filesystem::path &directory) {
  Loader loader(directory);
  return std::shared_ptr<const ModelPackage>(new ModelPackage(loader));
}

Input load_input(const std::filesystem::path &path, const Geometry &geometry) {
  HFModel archive;
  open_archive(archive, path);
  const auto latent = tensor_info(archive, "initial_latent", "F32");
  const auto caption = tensor_info(archive, "encoder_hidden_states", "F32");
  if (latent.shape.size() != 4 || latent.shape[0] != 1 ||
      latent.shape[1] != static_cast<std::size_t>(geometry.input_channels) ||
      caption.shape.size() != 3 || caption.shape[0] != 1 ||
      caption.shape[2] != static_cast<std::size_t>(geometry.caption_width))
    throw std::invalid_argument(
        "Unexpected PixArt latent or encoded caption shape");

  const int height = extent(latent.shape[2]);
  const int width = extent(latent.shape[3]);
  extent(caption.shape[1]);
  std::vector<std::int64_t> mask;
  HFModel::TensorInfo mask_info;
  if (archive.get_tensor_info("encoder_attention_mask", mask_info)) {
    if (mask_info.dtype != "I64" ||
        mask_info.shape != Shape{1, caption.shape[1]})
      throw std::invalid_argument(
          "Unexpected PixArt caption mask shape or dtype");
    const auto bytes = tensor_bytes(archive, "encoder_attention_mask");
    mask.resize(caption.shape[1]);
    std::memcpy(mask.data(), bytes.data(), bytes.size());
  }
  return {height, width, read_float(archive, "initial_latent"),
          read_float(archive, "encoder_hidden_states"), std::move(mask)};
}

diffusion::LinearDdimConfig load_scheduler(const std::filesystem::path &path) {
  const auto payload = file_io::read_binary_snapshot(path);
  if (!payload)
    throw std::invalid_argument("Cannot open PixArt scheduler file " +
                                path.string());
  const auto &bytes = payload.value();
  const auto j = Json::parse(bytes.begin(), bytes.end());
  if (j.value("_class_name", "DDIMScheduler") != "DDIMScheduler" ||
      j.value("beta_schedule", "linear") != "linear" ||
      j.value("prediction_type", "epsilon") != "epsilon" ||
      j.value("timestep_spacing", "leading") != "leading" ||
      j.value("thresholding", false) ||
      j.value("rescale_betas_zero_snr", false) ||
      !j.value("trained_betas", Json()).is_null())
    throw std::invalid_argument(
        "Unsupported PixArt DDIM scheduler configuration");

  const bool clips = j.value("clip_sample", true);
  const auto range =
      clips ? std::optional(j.value("clip_sample_range", 1.0f)) : std::nullopt;
  return {positive(j, "num_train_timesteps"),
          j.value("beta_start", 0.0001f),
          j.value("beta_end", 0.02f),
          integer(j.value("steps_offset", Json(0)), "steps_offset"),
          j.value("set_alpha_to_one", true),
          range};
}

} // namespace vulformer::pixart
