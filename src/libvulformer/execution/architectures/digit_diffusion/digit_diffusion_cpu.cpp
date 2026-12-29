#include "execution/architectures/digit_diffusion/digit_diffusion_cpu.hpp"

#include "execution/architectures/common/image_diffusion_pixels.hpp"

#include "execution/architectures/common/cpu_diffusion_invocation.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_float32_spatial.hpp"
#include "gemm_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace vulformer::digit_diffusion {
namespace {

using Conv = PreparedCpuFloat32SpatialConvolution;
using Direction = SpatialConvolutionDirection;
using Binding = ModelExecutionTensorBinding;
using Writable = std::span<float>;
using Readable = std::span<const float>;

std::size_t spatial_size(CpuImageShape shape) {
  return static_cast<std::size_t>(shape.height) * shape.width;
}

CpuImageShape with_channels(CpuImageShape shape, int channels) {
  return {channels, shape.height, shape.width};
}

Conv convolution(CpuImageShape input, const Affine &weights, int kernel,
                 int stride = 1, int padding = 0,
                 Direction direction = Direction::Forward) {
  return Conv(input, weights.weight, weights.bias, kernel, stride, padding,
              direction);
}

Conv same_size_convolution(CpuImageShape input, const Affine &weights) {
  return convolution(input, weights, spatial_kernel, 1, spatial_kernel / 2);
}

void linear(Readable input, const Affine &weights, Writable output) {
  get_gemm_backend(GemmBackendKind::Cpu)
      ->execute({.output = output.data(),
                 .input = input.data(),
                 .weight = weights.weight.data(),
                 .bias = weights.bias.data(),
                 .n = static_cast<int>(input.size()),
                 .d = static_cast<int>(output.size()),
                 .b = 1,
                 .label = {}});
}

void silu(Writable values) {
  std::ranges::transform(values, values.begin(), cpu_float32_silu);
}

void add(Readable source, Writable destination) {
  std::ranges::transform(source, destination, destination.begin(),
                         std::plus<float>{});
}

void group_norm(Readable input, Writable output, CpuImageShape shape,
                const Affine &affine) {
  cpu_float32_group_norm(input, output, shape, normalization_groups,
                         affine.weight, affine.bias, normalization_epsilon);
}

void normalized_activation(Readable input, Writable output, CpuImageShape shape,
                           const Affine &affine) {
  group_norm(input, output, shape, affine);
  silu(output);
}

// All blocks share this request-local scratch. Skips that cross stages are
// kept in separate storage by the U-Net, so a later block can reuse these
// banks.
struct BlockScratch {
  CpuSpatialConvolutionScratch convolution;
  std::vector<float> normalized;
  std::vector<float> hidden;
  std::vector<float> skip;
  std::vector<float> channel_bias;
};

class PreparedResidual {
public:
  PreparedResidual(CpuImageShape input, const ResidualBlock &params)
      : params_(params), input_(input),
        input_conv_(same_size_convolution(input, params.input_conv)),
        output_(input_conv_.output_shape()),
        output_conv_(same_size_convolution(output_, params.output_conv)) {
    if (!params.skip.weight.empty())
      skip_.emplace(convolution(input, params.skip, 1));
  }

  void reserve(BlockScratch &work) const {
    input_conv_.reserve(work.convolution);
    output_conv_.reserve(work.convolution);
    work.normalized.resize(std::max(
        {work.normalized.size(), input_.elements(), output_.elements()}));
    work.hidden.resize(std::max(work.hidden.size(), output_.elements()));
    work.channel_bias.resize(std::max(
        work.channel_bias.size(), static_cast<std::size_t>(output_.channels)));
    if (skip_) {
      skip_->reserve(work.convolution);
      work.skip.resize(std::max(work.skip.size(), output_.elements()));
    }
  }

  void run(Readable input, Readable activated_embedding, Writable output,
           BlockScratch &work) const {
    auto normalized = Writable(work.normalized).first(input_.elements());
    auto hidden = Writable(work.hidden).first(output_.elements());
    auto bias = Writable(work.channel_bias).first(output_.channels);
    normalized_activation(input, normalized, input_, params_.input_norm);
    input_conv_.execute(normalized, hidden, work.convolution);

    // This projection is broadcast over the entire plane of its channel.
    linear(activated_embedding, params_.embedding, bias);
    const auto pixels = spatial_size(output_);
    for (std::size_t channel = 0; channel < bias.size(); ++channel) {
      for (auto &value : hidden.subspan(channel * pixels, pixels))
        value += bias[channel];
    }

    normalized = Writable(work.normalized).first(output_.elements());
    normalized_activation(hidden, normalized, output_, params_.output_norm);
    output_conv_.execute(normalized, output, work.convolution);
    if (skip_) {
      auto skip = Writable(work.skip).first(output_.elements());
      skip_->execute(input, skip, work.convolution);
      add(skip, output);
    } else {
      add(input, output);
    }
  }

private:
  const ResidualBlock &params_;
  CpuImageShape input_;
  Conv input_conv_;
  CpuImageShape output_;
  Conv output_conv_;
  std::optional<Conv> skip_;
};

TensorHandle allocate_attention_rows(CpuImageShape shape) {
  const auto desc = TensorDesc::f32(
      {static_cast<std::int64_t>(spatial_size(shape)), shape.channels});
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  return TensorHandle(desc, std::move(storage), 0, desc.byte_size);
}

Writable writable_rows(TensorHandle &tensor) {
  return {reinterpret_cast<float *>(tensor.storage()->host_ptr()),
          tensor.desc().element_count};
}

// Only the bottleneck uses attention. The CHW projections are packed into
// row-major heads for the existing prepared CPU attention and unpacked back
// into the spatial projection input. The four row buffers have one owner.
class PreparedBottleneckAttention {
public:
  PreparedBottleneckAttention(CpuImageShape shape,
                              const SpatialAttention &params, int heads)
      : params_(params), shape_(shape),
        qkv_projection_(convolution(shape, params.qkv, 1)),
        projection_(convolution(shape, params.output, 1)),
        qkv_(qkv_projection_.output_shape().elements()),
        query_(allocate_attention_rows(shape)),
        key_(allocate_attention_rows(shape)),
        value_(allocate_attention_rows(shape)),
        context_(allocate_attention_rows(shape)),
        attention_(Binding::input(query_), Binding::input(key_),
                   Binding::input(value_), Binding::output(context_), heads) {}

  void reserve(BlockScratch &work) const {
    qkv_projection_.reserve(work.convolution);
    projection_.reserve(work.convolution);
    work.normalized.resize(std::max(work.normalized.size(), shape_.elements()));
  }

  void run(Readable input, Writable output, BlockScratch &work) {
    auto normalized = Writable(work.normalized).first(shape_.elements());
    group_norm(input, normalized, shape_, params_.norm);
    qkv_projection_.execute(normalized, qkv_, work.convolution);

    const auto pixels = spatial_size(shape_);
    const auto channels = static_cast<std::size_t>(shape_.channels);
    const std::array row_groups{writable_rows(query_), writable_rows(key_),
                                writable_rows(value_)};
    for (std::size_t part = 0; part < row_groups.size(); ++part) {
      for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
          row_groups[part][pixel * channels + channel] =
              qkv_[(part * channels + channel) * pixels + pixel];
        }
      }
    }
    CpuFloat32DensePrimitiveExecutor{}.execute(attention_);
    const auto context = writable_rows(context_);
    for (std::size_t channel = 0; channel < channels; ++channel) {
      for (std::size_t pixel = 0; pixel < pixels; ++pixel)
        normalized[channel * pixels + pixel] =
            context[pixel * channels + channel];
    }
    projection_.execute(normalized, output, work.convolution);
    add(input, output);
  }

private:
  const SpatialAttention &params_;
  CpuImageShape shape_;
  Conv qkv_projection_;
  Conv projection_;
  std::vector<float> qkv_;
  TensorHandle query_, key_, value_, context_;
  PreparedCpuFloat32BidirectionalAttention attention_;
};

// Static token conditioning is computed once for the invocation. The timestep
// projection writes into the same embedding buffers on each denoiser step.
class Conditioning {
public:
  Conditioning(const ModelPackage &model, const DigitPrompt &prompt)
      : model_(model), global_(model.geometry.embedding_dim),
        intermediate_(global_.size()), embedding_(global_.size()),
        spatial_(CpuImageShape{1 + model.geometry.condition_channels,
                               model.geometry.height, model.geometry.width}
                     .elements()) {
    const auto &g = model.geometry;
    const auto token_width = static_cast<std::size_t>(g.token_embedding_dim);
    std::vector<float> tokens(prompt.tokens.size() * token_width);
    for (std::size_t slot = 0; slot < prompt.tokens.size(); ++slot) {
      for (std::size_t i = 0; i < token_width; ++i) {
        tokens[slot * token_width + i] =
            model.token_embedding[prompt.tokens[slot] * token_width + i] +
            model.position_embedding[slot * token_width + i];
      }
    }
    linear(tokens, model.condition_in, intermediate_);
    silu(intermediate_);
    linear(intermediate_, model.condition_out, global_);
    add(Readable(model.length_embedding)
            .subspan(prompt.length * global_.size(), global_.size()),
        global_);

    // PyTorch nearest interpolation selects floor(x * input_width / width).
    // The first plane is reserved for the noisy image on each invocation.
    const auto pixels = static_cast<std::size_t>(g.height) * g.width;
    const auto native_width =
        static_cast<std::int64_t>(g.max_digits) * g.slot_width;
    for (int x = 0; x < g.width; ++x) {
      const auto source_x = x * native_width / g.width;
      const auto token = prompt.tokens[source_x / g.slot_width];
      for (std::size_t channel = 0;
           channel < static_cast<std::size_t>(g.condition_channels);
           ++channel) {
        const auto value =
            model.spatial_embedding[token * static_cast<std::size_t>(
                                                g.condition_channels) +
                                    channel];
        for (int y = 0; y < g.height; ++y)
          spatial_[(channel + 1) * pixels + y * g.width + x] = value;
      }
    }

    constexpr float frequency_base = 10'000.0f;
    const float log_step = std::log(frequency_base) / (frequencies_.size() - 1);
    for (std::size_t i = 0; i < frequencies_.size(); ++i)
      frequencies_[i] = std::exp(-log_step * static_cast<float>(i));
  }

  Readable activated_embedding(int timestep) {
    std::array<float, time_embedding_width> time{};
    for (std::size_t i = 0; i < frequencies_.size(); ++i) {
      const float angle = timestep * frequencies_[i];
      time[i] = std::sin(angle);
      time[frequencies_.size() + i] = std::cos(angle);
    }
    linear(time, model_.time_in, intermediate_);
    silu(intermediate_);
    linear(intermediate_, model_.time_out, embedding_);
    add(global_, embedding_);
    silu(embedding_);
    return embedding_;
  }

  Readable image_input(Readable image) {
    std::ranges::copy(image, spatial_.begin());
    return spatial_;
  }

private:
  const ModelPackage &model_;
  std::vector<float> global_, intermediate_, embedding_, spatial_;
  std::array<float, time_embedding_width / 2> frequencies_;
};

CpuImageShape input_shape(const Geometry &g) {
  return {1 + g.condition_channels, g.height, g.width};
}

CpuImageShape middle_shape(const Geometry &g) {
  CpuImageShape middle{g.channels.back(), g.height, g.width};
  for (std::size_t i = 1; i < g.channels.size(); ++i) {
    middle.height /= resampling_stride;
    middle.width /= resampling_stride;
  }
  return middle;
}

struct DownStage {
  PreparedResidual block;
  CpuImageShape shape;
  std::optional<Conv> downsample;
  std::vector<float> retained_skip;
};

struct UpStage {
  Conv upsample;
  PreparedResidual block;
  CpuImageShape joined_shape;
};

// The last DDIM step has a clean coefficient of one and is already clipped.

} // namespace

class CpuDenoiser::Impl {
public:
  Impl(const ModelPackage &model, std::string_view prompt)
      : model_(model),
        conditioning_(model, encode_prompt(prompt, model.geometry)),
        input_(same_size_convolution(input_shape(model.geometry), model.input)),
        middle_shape_(middle_shape(model.geometry)),
        mid_in_(middle_shape_, model.mid_in),
        attention_(middle_shape_, model.attention,
                   model.geometry.attention_heads),
        mid_out_(middle_shape_, model.mid_out),
        output_(same_size_convolution(input_.output_shape(), model.output)) {
    prepare_stages();
  }

  // Execute the fixed U-Net order. Only the skip planes persist across a
  // down/up pair. The two main feature banks alternate between stages.
  void predict(Readable image, int timestep, Writable prediction) {
    if (image.size() != output_.output_shape().elements() ||
        prediction.size() != image.size() || timestep < 0 ||
        timestep >= model_.geometry.diffusion_steps)
      throw std::invalid_argument(
          "Digit denoiser input extent or timestep differs");

    const auto embedding = conditioning_.activated_embedding(timestep);
    const auto first_shape = input_.output_shape();
    auto a = Writable(features_a_);
    auto b = Writable(features_b_);
    input_.execute(conditioning_.image_input(image),
                   a.first(first_shape.elements()), work_.convolution);
    for (auto &stage : down_) {
      const auto extent = stage.shape.elements();
      stage.block.run(a.first(extent), embedding, b.first(extent), work_);
      if (stage.downsample) {
        std::ranges::copy(b.first(extent), stage.retained_skip.begin());
        const auto next = stage.downsample->output_shape().elements();
        stage.downsample->execute(b.first(extent), a.first(next),
                                  work_.convolution);
      }
    }

    const auto middle = middle_shape_.elements();
    mid_in_.run(b.first(middle), embedding, a.first(middle), work_);
    attention_.run(a.first(middle), b.first(middle), work_);
    mid_out_.run(b.first(middle), embedding, a.first(middle), work_);
    auto current_size = middle;
    for (std::size_t i = 0; i < up_.size(); ++i) {
      const auto &stage = up_[i];
      const auto next = stage.upsample.output_shape().elements();
      stage.upsample.execute(a.first(current_size), b.first(next),
                             work_.convolution);
      const auto &skip = down_[down_.size() - 2 - i].retained_skip;
      std::ranges::copy(skip, b.begin() + next);
      stage.block.run(b.first(stage.joined_shape.elements()), embedding,
                      a.first(next), work_);
      current_size = next;
    }

    auto normalized = b.first(first_shape.elements());
    normalized_activation(a.first(current_size), normalized, first_shape,
                          model_.output_norm);
    output_.execute(normalized, prediction, work_.convolution);
  }

private:
  // Reserve every stage's immutable geometry and maximum workspace up front.
  // No image extent, prepared attention binding or scratch changes per step.
  void prepare_stages() {
    input_.reserve(work_.convolution);
    output_.reserve(work_.convolution);
    mid_in_.reserve(work_);
    attention_.reserve(work_);
    mid_out_.reserve(work_);

    auto shape = input_.output_shape();
    auto max_a = shape.elements();
    auto max_b = max_a;
    const auto &g = model_.geometry;
    for (std::size_t i = 0; i < g.channels.size(); ++i) {
      DownStage stage{
          PreparedResidual(shape, model_.down_blocks[i]), shape, {}, {}};
      stage.block.reserve(work_);
      if (i < model_.downsamples.size()) {
        stage.downsample.emplace(
            convolution(shape, model_.downsamples[i], resampling_kernel,
                        resampling_stride, resampling_padding));
        stage.downsample->reserve(work_.convolution);
        stage.retained_skip.resize(shape.elements());
        shape = stage.downsample->output_shape();
      }
      max_a = std::max(max_a, stage.shape.elements());
      max_b = std::max(max_b, stage.shape.elements());
      down_.push_back(std::move(stage));
    }

    for (std::size_t i = 0; i < model_.upsamples.size(); ++i) {
      auto layer = convolution(shape, model_.upsamples[i], resampling_kernel,
                               resampling_stride, resampling_padding,
                               Direction::Transposed);
      shape = layer.output_shape();
      const auto joined = with_channels(shape, 2 * shape.channels);
      PreparedResidual block(joined, model_.up_blocks[i]);
      layer.reserve(work_.convolution);
      block.reserve(work_);
      max_a = std::max(max_a, shape.elements());
      max_b = std::max(max_b, joined.elements());
      up_.push_back({std::move(layer), std::move(block), joined});
    }

    features_a_.resize(max_a);
    features_b_.resize(max_b);
  }

  const ModelPackage &model_;
  Conditioning conditioning_;
  Conv input_;
  CpuImageShape middle_shape_;
  PreparedResidual mid_in_;
  PreparedBottleneckAttention attention_;
  PreparedResidual mid_out_;
  Conv output_;
  std::vector<DownStage> down_;
  std::vector<UpStage> up_;
  BlockScratch work_;
  std::vector<float> features_a_, features_b_;
};

CpuDenoiser::CpuDenoiser(const ModelPackage &model, std::string_view prompt)
    : impl_(std::make_unique<Impl>(model, prompt)) {}

CpuDenoiser::~CpuDenoiser() = default;

void CpuDenoiser::predict(Readable image, int timestep, Writable prediction) {
  impl_->predict(image, timestep, prediction);
}

// The invocation owns the noisy image, pending prediction and publication.
// A step can update only this private state, and only the last can produce an
// image.
class CpuGeneration::Impl {
public:
  Impl(const ModelPackage &model, std::string_view prompt,
       Readable initial_noise, int sampling_steps)
      : shape_{1, model.geometry.height, model.geometry.width},
        invocation_(shape_.elements(), initial_noise,
                    diffusion::DdimSchedule::cosine_endpoints(
                        model.geometry.diffusion_steps, sampling_steps)),
        prediction_(shape_.elements()), pixels_(prediction_.size()),
        denoiser_(model, prompt) {}

  GenerationProgress advance(std::stop_token cancellation) {
    return invocation_.advance(
        cancellation,
        [&](Readable image, int time) {
          denoiser_.predict(image, time, prediction_);
          return Readable(prediction_);
        },
        [&](std::vector<float> &&image) {
          std::ranges::transform(image, pixels_.begin(), diffusion::quantize_pixel);
          return Image{shape_.height, shape_.width, std::move(pixels_)};
        });
  }

  std::optional<Image> take_result() { return invocation_.take_result(); }

private:
  CpuImageShape shape_;
  diffusion::CpuDdimInvocation<Image> invocation_;
  std::vector<float> prediction_;
  std::vector<std::uint8_t> pixels_;
  CpuDenoiser denoiser_;
};

CpuGeneration::CpuGeneration(const ModelPackage &model, std::string_view prompt,
                             Readable initial_noise, int sampling_steps)
    : impl_(std::make_unique<Impl>(model, prompt, initial_noise,
                                   sampling_steps)) {}

CpuGeneration::~CpuGeneration() = default;

GenerationProgress CpuGeneration::advance(std::stop_token cancellation) {
  return impl_->advance(cancellation);
}

std::optional<Image> CpuGeneration::take_result() {
  return impl_->take_result();
}

} // namespace vulformer::digit_diffusion
