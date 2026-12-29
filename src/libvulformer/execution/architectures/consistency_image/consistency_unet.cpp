#include "execution/architectures/consistency_image/consistency_unet.hpp"

#include "core/checked/checked.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace vulformer::consistency_image {
namespace {

using Json = nlohmann::json;
using Kind = OperationKind;

constexpr int image_kernel = 3;
constexpr int resample_factor = 2;
constexpr int time_expansion = 4;
constexpr float position_period = 10'000.0f;

int positive(const Json &value) {
  auto result = value.is_number_unsigned()
                    ? checked::try_narrow<int>(value.get<std::uint64_t>())
                : value.is_number_integer()
                    ? checked::try_narrow<int>(value.get<std::int64_t>())
                    : checked::try_narrow<int>(0);
  if (!result || result.value() <= 0)
    throw std::invalid_argument("Invalid consistency U-Net dimension");
  return result.value();
}

int product(int left, int right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument("Consistency U-Net dimension overflows");
  return result.value();
}

struct Config {
  ImageGeometry geometry;
  std::vector<int> widths;
  std::vector<bool> down_attention, up_attention;
  int layers, groups, mid_groups, head, time_width;
  float epsilon;
};

std::vector<bool> read_blocks(const Json &blocks, std::size_t stages,
                              const char *residual, const char *attention) {
  if (!blocks.is_array() || blocks.size() != stages)
    throw std::invalid_argument("Consistency U-Net block list has wrong size");
  std::vector<bool> result;
  for (const auto &block : blocks) {
    if (block != attention && block != residual)
      throw std::invalid_argument("Unsupported consistency U-Net block " +
                                  block.dump());
    result.push_back(block == attention);
  }
  return result;
}

Config read_config(const Json &j) {
  if (j.at("_class_name") != "UNet2DModel" ||
      j.value("act_fn", "silu") != "silu" || !j.value("add_attention", true) ||
      j.value("center_input_sample", false) ||
      !j.value("class_embed_type", Json()).is_null() ||
      j.value("downsample_type", "conv") != "resnet" ||
      j.value("upsample_type", "conv") != "resnet" ||
      j.value("resnet_time_scale_shift", "default") != "scale_shift" ||
      j.value("time_embedding_type", "positional") != "positional" ||
      !j.value("flip_sin_to_cos", true) || j.value("freq_shift", 0) != 0 ||
      j.value("mid_block_scale_factor", 1.0f) != 1.0f ||
      j.value("mid_block_type", Json("UNetMidBlock2D")) != "UNetMidBlock2D")
    throw std::invalid_argument(
        "Unsupported Diffusers consistency U-Net profile");

  const int side = positive(j.at("sample_size"));
  const int channels = positive(j.at("in_channels"));
  if (channels != 3 || positive(j.at("out_channels")) != channels)
    throw std::invalid_argument(
        "Consistency image requires RGB input and output");
  const int classes = positive(j.at("num_class_embeds"));
  const int layers = positive(j.at("layers_per_block"));
  if (!checked::try_add(layers, 1))
    throw std::invalid_argument("Consistency U-Net layer count overflows");
  const int groups = positive(j.at("norm_num_groups"));
  const auto mid = j.value("attn_norm_num_groups", Json());
  const int mid_groups = mid.is_null() ? 0 : positive(mid);
  const int head = positive(j.at("attention_head_dim"));
  const float epsilon = j.value("norm_eps", 1e-5f);
  if (!std::isfinite(epsilon) || !(epsilon > 0))
    throw std::invalid_argument(
        "Invalid consistency U-Net normalization epsilon");

  const auto &widths = j.at("block_out_channels");
  if (!widths.is_array() || widths.empty())
    throw std::invalid_argument("Consistency U-Net needs at least one block");
  Config result{{side, channels, classes},
                {},
                {},
                {},
                layers,
                groups,
                mid_groups,
                head,
                0,
                epsilon};
  result.down_attention =
      read_blocks(j.at("down_block_types"), widths.size(),
                  "ResnetDownsampleBlock2D", "AttnDownBlock2D");
  result.up_attention = read_blocks(j.at("up_block_types"), widths.size(),
                                    "ResnetUpsampleBlock2D", "AttnUpBlock2D");
  int stage_side = side;
  for (std::size_t stage = 0; stage < widths.size(); ++stage) {
    const int channels = positive(widths[stage]);
    if (channels % groups || ((result.down_attention[stage] ||
                               result.up_attention[widths.size() - 1 - stage] ||
                               stage + 1 == widths.size()) &&
                              channels % head))
      throw std::invalid_argument(
          "Consistency U-Net channels do not fit groups or heads");
    product(channels, product(image_kernel, image_kernel));
    result.widths.push_back(channels);
    if (stage + 1 < widths.size()) {
      if (stage_side % resample_factor)
        throw std::invalid_argument(
            "Consistency U-Net cannot restore odd skip shapes");
      stage_side /= resample_factor;
    }
  }
  if (mid_groups && result.widths.back() % mid_groups)
    throw std::invalid_argument(
        "Consistency U-Net mid attention groups do not fit");
  const auto time = j.value("time_embedding_dim", Json());
  result.time_width = time.is_null()
                          ? product(result.widths.front(), time_expansion)
                          : positive(time);
  product(side, side);
  return result;
}

class Builder {
public:
  Builder(Unet &model, const std::filesystem::path &root)
      : model_(model), config_(open(root)) {}

  void build() {
    const auto g = config_.geometry;
    model_.geometry = g;
    const int base = config_.widths.front();
    const int time_width = config_.time_width;
    model_.image = buffer({g.channels, g.side, g.side});
    model_.time = buffer({base, 1, 1});
    model_.label = buffer({time_width, 1, 1});
    model_.class_embedding =
        tensor("class_embedding.weight", {g.classes, time_width});
    const auto half = base / 2;
    model_.time_frequencies.resize(half);
    for (int k = 0; k < half; ++k)
      model_.time_frequencies[k] =
          std::exp(-std::log(position_period) * k / half);

    const auto time =
        project(model_.time, time_width, "time_embedding.linear_1");
    const auto activated = emit(Kind::Silu, shape(time), {time});
    const auto embedding =
        project(activated, time_width, "time_embedding.linear_2");
    const auto conditioned =
        emit(Kind::Add, shape(embedding), {embedding, model_.label});
    condition_ = emit(Kind::Silu, shape(conditioned), {conditioned});

    auto hidden = conv(model_.image, base, image_kernel, "conv_in");
    checkpoint(hidden, "conv_in");
    std::vector<BufferId> skips{hidden};
    hidden = down(hidden, skips);
    hidden = middle(hidden);
    hidden = up(hidden, skips);
    if (!skips.empty())
      throw std::logic_error("Consistency U-Net leaves unused skip tensors");
    hidden = norm(hidden, config_.groups, "conv_norm_out");
    hidden = emit(Kind::Silu, shape(hidden), {hidden});
    model_.prediction = conv(hidden, g.channels, image_kernel, "conv_out");
    checkpoint(model_.prediction, "conv_out");
    assign_slots();
  }

private:
  Config open(const std::filesystem::path &root) {
    const auto dir = root / "unet";
    if (!archive_.load_config(dir.string()))
      throw std::invalid_argument("Cannot read Diffusers U-Net config.json");
    auto config = read_config(archive_.get_config());
    const auto path = dir / "diffusion_pytorch_model.safetensors";
    auto stream = std::make_shared<std::ifstream>(path, std::ios::binary);
    if (!*stream || !archive_.load_single_tensor_metadata_stream(
                        std::move(stream), path.filename().string()))
      throw std::invalid_argument("Cannot read Diffusers U-Net Safetensors");
    return config;
  }

  ParameterId tensor(const std::string &name, std::initializer_list<int> dims) {
    HFModel::TensorInfo info;
    if (!archive_.get_tensor_info(name, info) || info.dtype != "F32" ||
        !std::ranges::equal(info.shape, dims, [](std::size_t a, int b) {
          return a == static_cast<std::size_t>(b);
        }))
      throw std::invalid_argument(
          "Missing or incompatible consistency U-Net tensor " + name);
    std::vector<std::uint8_t> bytes;
    if (!archive_.read_tensor_data(name, bytes))
      throw std::invalid_argument("Cannot read consistency U-Net tensor " +
                                  name);
    const auto id = model_.parameters.size();
    model_.parameters.push_back(HFModel::to_float32(bytes, "F32"));
    return id;
  }

  BufferId buffer(Shape shape) {
    const auto id = model_.buffers.size();
    model_.buffers.push_back({shape, 0});
    last_use_.push_back(model_.operations.size());
    return id;
  }

  Shape shape(BufferId id) const { return model_.buffers[id].shape; }

  BufferId emit(Kind kind, Shape out, std::initializer_list<BufferId> inputs,
                std::array<ParameterId, 2> params = {}, int extent = 0,
                float epsilon = 0.0f) {
    const auto output = buffer(out);
    auto &operation = model_.operations.emplace_back(
        Operation{kind, {}, output, params, extent, epsilon, {}});
    std::ranges::copy(inputs, operation.inputs.begin());
    for (const auto id : inputs)
      last_use_[id] = model_.operations.size() - 1;
    return output;
  }

  void checkpoint(BufferId output, const std::string &name) {
    if (model_.operations.back().output != output)
      throw std::logic_error(
          "Consistency U-Net checkpoint has the wrong owner");
    model_.operations.back().checkpoint = name;
  }

  BufferId conv(BufferId in, int out, int kernel, const std::string &name) {
    auto g = shape(in);
    product(g.channels, product(kernel, kernel));
    const auto weights =
        tensor(name + ".weight", {out, g.channels, kernel, kernel});
    g.channels = out;
    const auto bias = tensor(name + ".bias", {out});
    return emit(Kind::Convolution, g, {in}, {weights, bias}, kernel);
  }

  BufferId project(BufferId in, int out, const std::string &name) {
    auto g = shape(in);
    const auto weights = tensor(name + ".weight", {out, g.channels});
    g.channels = out;
    const auto bias = tensor(name + ".bias", {out});
    return emit(Kind::Projection, g, {in}, {weights, bias});
  }

  BufferId norm(BufferId in, int groups, const std::string &name) {
    const auto g = shape(in);
    const auto weights = tensor(name + ".weight", {g.channels});
    const auto bias = tensor(name + ".bias", {g.channels});
    return emit(Kind::GroupNorm, g, {in}, {weights, bias}, groups,
                config_.epsilon);
  }

  BufferId resize(BufferId in, Kind kind) {
    if (kind != Kind::Reduce && kind != Kind::Expand)
      return in;
    auto g = shape(in);
    if (kind == Kind::Reduce) {
      g.height /= resample_factor;
      g.width /= resample_factor;
    } else {
      g.height = product(g.height, resample_factor);
      g.width = product(g.width, resample_factor);
    }
    return emit(kind, g, {in});
  }

  BufferId residual(BufferId in, int out, const std::string &name,
                    Kind resize_kind = Kind::Add) {
    auto hidden = norm(in, config_.groups, name + ".norm1");
    hidden = emit(Kind::Silu, shape(hidden), {hidden});
    hidden = resize(hidden, resize_kind);
    hidden = conv(hidden, out, image_kernel, name + ".conv1");
    const auto modulation =
        project(condition_, product(out, 2), name + ".time_emb_proj");
    hidden = norm(hidden, config_.groups, name + ".norm2");
    hidden = emit(Kind::Modulate, shape(hidden), {hidden, modulation});
    hidden = emit(Kind::Silu, shape(hidden), {hidden});
    hidden = conv(hidden, out, image_kernel, name + ".conv2");

    auto shortcut = resize(in, resize_kind);
    if (shape(shortcut).channels != out)
      shortcut = conv(shortcut, out, 1, name + ".conv_shortcut");
    hidden = emit(Kind::Add, shape(hidden), {hidden, shortcut});
    checkpoint(hidden, name);
    return hidden;
  }

  BufferId attention(BufferId in, int groups, const std::string &name) {
    const auto g = shape(in);
    const auto normalized =
        groups ? norm(in, groups, name + ".group_norm") : in;
    const auto rows = emit(Kind::ToRows, g, {normalized});
    const auto q = project(rows, g.channels, name + ".to_q");
    const auto k = project(rows, g.channels, name + ".to_k");
    const auto v = project(rows, g.channels, name + ".to_v");
    const auto attended =
        emit(Kind::Attention, g, {q, k, v}, {}, g.channels / config_.head);
    const auto projected = project(attended, g.channels, name + ".to_out.0");
    const auto spatial = emit(Kind::ToPlanes, g, {projected});
    const auto result = emit(Kind::Add, g, {spatial, in});
    checkpoint(result, name);
    return result;
  }

  BufferId down(BufferId hidden, std::vector<BufferId> &skips) {
    for (std::size_t stage = 0; stage < config_.widths.size(); ++stage) {
      const auto name = "down_blocks." + std::to_string(stage);
      const int channels = config_.widths[stage];
      for (int layer = 0; layer < config_.layers; ++layer) {
        const auto index = std::to_string(layer);
        hidden = residual(hidden, channels, name + ".resnets." + index);
        if (config_.down_attention[stage])
          hidden =
              attention(hidden, config_.groups, name + ".attentions." + index);
        skips.push_back(hidden);
      }
      if (stage + 1 < config_.widths.size()) {
        hidden =
            residual(hidden, channels, name + ".downsamplers.0", Kind::Reduce);
        skips.push_back(hidden);
      }
    }
    return hidden;
  }

  BufferId middle(BufferId hidden) {
    const int channels = config_.widths.back();
    hidden = residual(hidden, channels, "mid_block.resnets.0");
    hidden = attention(hidden, config_.mid_groups, "mid_block.attentions.0");
    return residual(hidden, channels, "mid_block.resnets.1");
  }

  BufferId up(BufferId hidden, std::vector<BufferId> &skips) {
    const auto count = config_.widths.size();
    for (std::size_t stage = 0; stage < count; ++stage) {
      const auto name = "up_blocks." + std::to_string(stage);
      const int channels = config_.widths[count - 1 - stage];
      for (int layer = 0; layer <= config_.layers; ++layer) {
        const auto skip = skips.back();
        skips.pop_back();
        auto g = shape(hidden);
        const auto sg = shape(skip);
        const auto combined = checked::try_add(g.channels, sg.channels);
        if (!combined || g.height != sg.height || g.width != sg.width)
          throw std::invalid_argument("Consistency U-Net skip shapes differ");
        g.channels = combined.value();
        hidden = emit(Kind::Concatenate, g, {hidden, skip});
        const auto index = std::to_string(layer);
        hidden = residual(hidden, channels, name + ".resnets." + index);
        if (config_.up_attention[stage])
          hidden =
              attention(hidden, config_.groups, name + ".attentions." + index);
      }
      if (stage + 1 < count)
        hidden =
            residual(hidden, channels, name + ".upsamplers.0", Kind::Expand);
    }
    return hidden;
  }

  // Assign each output at its birth. An input's slot cannot be overwritten
  // until the operation that last reads it has finished. Long-lived skips
  // occupy real storage throughout their lifetime just like the inputs.
  void assign_slots() {
    std::vector<std::size_t> busy_until;
    for (BufferId id = 0; id < model_.buffers.size(); ++id) {
      auto &buffer = model_.buffers[id];
      const auto birth = id <= model_.label ? 0 : id - model_.label - 1;
      const auto elements = buffer.shape.elements();

      std::size_t best = busy_until.size();
      for (std::size_t slot = 0; slot < busy_until.size(); ++slot) {
        if (busy_until[slot] >= birth)
          continue;
        const auto capacity = model_.slot_elements[slot];
        if (best == busy_until.size() ||
            std::max(elements, capacity) - std::min(elements, capacity) <
                std::max(elements, model_.slot_elements[best]) -
                    std::min(elements, model_.slot_elements[best]))
          best = slot;
      }
      buffer.slot = best;
      if (best == busy_until.size()) {
        busy_until.push_back(last_use_[id]);
        model_.slot_elements.push_back(elements);
      } else {
        busy_until[best] = last_use_[id];
        model_.slot_elements[best] =
            std::max(model_.slot_elements[best], elements);
      }
    }
  }

  Unet &model_;
  HFModel archive_;
  Config config_;
  std::vector<std::size_t> last_use_;
  BufferId condition_ = 0;
};

} // namespace

std::shared_ptr<const Unet> Unet::load(const std::filesystem::path &root) {
  auto result = std::make_shared<Unet>();
  Builder(*result, root).build();
  return result;
}

void Unet::encode_time(float timestep, std::span<float> features) const {
  if (!std::isfinite(timestep) ||
      features.size() != buffers[time].shape.elements())
    throw std::invalid_argument("Invalid consistency U-Net timestep binding");
  const auto half = time_frequencies.size();
  for (std::size_t k = 0; k < half; ++k) {
    const auto angle = timestep * time_frequencies[k];
    features[k] = std::cos(angle);
    features[k + half] = std::sin(angle);
  }
  if (features.size() % 2)
    features.back() = 0.0f;
}

std::span<const float> Unet::class_features(int class_id) const {
  if (class_id < 0 || class_id >= geometry.classes)
    throw std::invalid_argument(
        "Consistency image class label is out of range");
  const auto width = buffers[label].shape.elements();
  return std::span<const float>(parameters[class_embedding])
      .subspan(class_id * width, width);
}

} // namespace vulformer::consistency_image
