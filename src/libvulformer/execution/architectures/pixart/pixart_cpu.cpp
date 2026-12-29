#include "execution/architectures/pixart/pixart_cpu.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_float32_spatial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vulformer::pixart {
namespace {

using Binding = ModelExecutionTensorBinding;
using Linear = PreparedCpuFloat32LinearProjection;
using Norm = PreparedCpuFloat32LayerNorm;
using Attention = PreparedCpuFloat32BidirectionalAttention;
using Add = PreparedCpuFloat32ResidualAdd;

constexpr float output_norm_epsilon = 1.0e-6f;
constexpr double sinusoidal_period = 10'000.0;
constexpr float masked_caption_bias = -10'000.0f;

TensorHandle matrix(std::int64_t rows, std::int64_t cols) {
  const auto desc = TensorDesc::f32({rows, cols});
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  return TensorHandle(desc, std::move(storage), 0, desc.byte_size);
}

std::span<float> data(TensorHandle &tensor) {
  return {reinterpret_cast<float *>(tensor.storage()->host_ptr()) +
              tensor.offset_bytes() / sizeof(float),
          tensor.desc().element_count};
}

std::span<const float> data(const TensorHandle &tensor) {
  return {reinterpret_cast<const float *>(
              std::as_const(*tensor.storage()).host_ptr()) +
              tensor.offset_bytes() / sizeof(float),
          tensor.desc().element_count};
}

Linear project(const TensorHandle &in, const Projection &weights,
               const TensorHandle &out) {
  return {Binding::input(in), TransformerWeightParameter(weights.weight),
          weights.bias, Binding::output(out)};
}

Attention attend(const TensorHandle &q, const TensorHandle &k,
                 const TensorHandle &v, const TensorHandle &out, int heads,
                 std::span<const float> bias = {}) {
  return {Binding::input(q),
          Binding::input(k),
          Binding::input(v),
          Binding::output(out),
          static_cast<std::size_t>(heads),
          bias};
}

Add add(const TensorHandle &left, const TensorHandle &right,
        const TensorHandle &out) {
  return {Binding::input(left), Binding::input(right), Binding::output(out)};
}

void trace(DenoiserTrace *observer, DenoiserStage stage,
           const TensorHandle &tensor, std::size_t block = 0) {
  if (observer)
    observer->completed(stage, block, data(tensor));
}

// Spatial layout is fixed when preparing an invocation. The same row order
// is used to pack input patches and unpatchify the learned output projection.
struct Grid {
  const Geometry &g;
  const int height, width, rows, cols;
  const std::int64_t count;
  const std::size_t pixels;

  Grid(const Geometry &g, int height, int width)
      : g(g), height(height), width(width), rows(height / g.patch_size),
        cols(width / g.patch_size),
        count(static_cast<std::int64_t>(rows) * cols),
        pixels(CpuImageShape{1, height, width}.elements()) {
    if (height % g.patch_size || width % g.patch_size)
      throw std::invalid_argument(
          "PixArt latents must contain complete patches");
  }

  void patchify(std::span<const float> latent, std::span<float> patches) const {
    const auto patch = g.patch_size;
    auto out = patches.begin();
    for (int y = 0; y < height; y += patch) {
      for (int x = 0; x < width; x += patch) {
        for (int c = 0; c < g.input_channels; ++c) {
          for (int py = 0; py < patch; ++py) {
            const auto start = c * pixels + (y + py) * width + x;
            out = std::copy_n(latent.begin() + start, patch, out);
          }
        }
      }
    }
  }

  void unpatchify(std::span<const float> patches,
                  std::span<float> output) const {
    const auto patch = g.patch_size;
    auto in = patches.begin();
    for (int y = 0; y < height; y += patch) {
      for (int x = 0; x < width; x += patch) {
        for (int py = 0; py < patch; ++py) {
          for (int px = 0; px < patch; ++px) {
            const auto pixel = (y + py) * width + x + px;
            for (int c = 0; c < g.output_channels; ++c)
              output[c * pixels + pixel] = *in++;
          }
        }
      }
    }
  }

  // The two position halves encode width first, then height. Diffusers
  // rescales each axis to the base square grid size before forming features.
  std::vector<float> positions(std::size_t size) const {
    std::vector<float> result(size);
    const int frequencies = g.width / 4;
    const int base = g.sample_size / g.patch_size;
    auto out = result.begin();
    for (int y = 0; y < rows; ++y) {
      for (int x = 0; x < cols; ++x) {
        const float coordinates[] = {
            x / (static_cast<float>(cols) / base) / g.interpolation_scale,
            y / (static_cast<float>(rows) / base) / g.interpolation_scale,
        };
        for (const float coordinate : coordinates) {
          for (int i = 0; i < frequencies; ++i) {
            const auto angle =
                coordinate / std::pow(sinusoidal_period,
                                      static_cast<double>(i) / frequencies);
            out[i] = static_cast<float>(std::sin(angle));
            out[frequencies + i] = static_cast<float>(std::cos(angle));
          }
          out += 2 * frequencies;
        }
      }
    }
    return result;
  }
};

// Timestep is the only conditioning that changes per denoising pass.
class TimeEmbedding {
public:
  explicit TimeEmbedding(const ModelPackage &model)
      : input_(matrix(1, timestep_features)),
        first_(matrix(1, model.geometry.width)),
        embedded_(matrix(1, model.geometry.width)),
        activation_(matrix(1, model.geometry.width)),
        modulation_(matrix(1, block_modulation_parts * model.geometry.width)),
        in_(project(input_, model.time_in, first_)),
        out_(project(first_, model.time_out, embedded_)),
        modulate_(project(activation_, model.time_modulation, modulation_)) {
    const float log_period = static_cast<float>(std::log(sinusoidal_period));
    for (std::size_t i = 0; i < frequencies_.size(); ++i)
      frequencies_[i] = std::exp((-log_period * i) / frequencies_.size());
  }

  void run(const CpuFloat32DensePrimitiveExecutor &cpu, int timestep,
           DenoiserTrace *observer) {
    auto source = data(input_);
    for (std::size_t i = 0; i < frequencies_.size(); ++i) {
      const auto angle = timestep * frequencies_[i];
      source[i] = std::cos(angle);
      source[i + frequencies_.size()] = std::sin(angle);
    }
    cpu.execute(in_);
    std::ranges::transform(data(first_), data(first_).begin(),
                           cpu_float32_silu);
    cpu.execute(out_);
    std::ranges::transform(data(embedded_), data(activation_).begin(),
                           cpu_float32_silu);
    cpu.execute(modulate_);
    trace(observer, DenoiserStage::TimeModulation, modulation_);
    trace(observer, DenoiserStage::EmbeddedTimestep, embedded_);
  }

  std::span<const float> modulation() const { return data(modulation_); }
  std::span<const float> embedded() const { return data(embedded_); }

private:
  TensorHandle input_, first_, embedded_, activation_, modulation_;
  Linear in_, out_, modulate_;
  std::array<float, timestep_features / 2> frequencies_;
};

std::int64_t caption_rows(const Input &input, int width) {
  if (input.caption.empty() || input.caption.size() % width != 0 ||
      !std::ranges::all_of(input.caption,
                           [](float value) { return std::isfinite(value); }))
    throw std::invalid_argument("Invalid PixArt encoded caption");
  const auto rows =
      checked::try_narrow<std::int64_t>(input.caption.size() / width);
  if (!rows)
    throw std::invalid_argument("PixArt context row count overflows");
  return rows.value();
}

std::vector<float> caption_bias(std::span<const std::int64_t> mask,
                                std::int64_t rows) {
  if (!mask.empty() && (mask.size() != static_cast<std::size_t>(rows) ||
                        !std::ranges::all_of(mask, [](auto value) {
                          return value == 0 || value == 1;
                        })))
    throw std::invalid_argument(
        "PixArt caption mask requires one binary value per row");
  std::vector<float> bias(mask.size());
  std::ranges::transform(mask, bias.begin(), [](auto visible) {
    return visible ? 0.0f : masked_caption_bias;
  });
  return bias;
}

TensorHandle project_caption(const CpuFloat32DensePrimitiveExecutor &cpu,
                             const ModelPackage &model, const Input &input) {
  const auto rows = caption_rows(input, model.geometry.caption_width);
  auto source = matrix(rows, model.geometry.caption_width);
  auto hidden = matrix(rows, model.geometry.width);
  auto projected = matrix(rows, model.geometry.width);
  std::ranges::copy(input.caption, data(source).begin());
  cpu.execute(project(source, model.caption_in, hidden));
  std::ranges::transform(data(hidden), data(hidden).begin(),
                         cpu_float32_gelu_pytorch_tanh);
  cpu.execute(project(hidden, model.caption_out, projected));
  return projected;
}

void modulate(TensorHandle &rows, std::span<const float> shift,
              std::span<const float> scale) {
  auto buffer = data(rows);
  const auto width = shift.size();
  for (std::size_t offset = 0; offset < buffer.size(); offset += width) {
    for (std::size_t col = 0; col < width; ++col)
      buffer[offset + col] =
          buffer[offset + col] * (1.0f + scale[col]) + shift[col];
  }
}

void gate(TensorHandle &rows, std::span<const float> weights) {
  auto buffer = data(rows);
  const auto width = weights.size();
  for (std::size_t offset = 0; offset < buffer.size(); offset += width) {
    for (std::size_t col = 0; col < width; ++col)
      buffer[offset + col] *= weights[col];
  }
}

// A complete block settles all temporary rows before the next block uses
// them. Caption K/V are distinct for each block and live across timesteps.
struct Scratch {
  TensorHandle hidden, alternate, normal, q, k, v, context, delta, expanded;
  std::vector<float> modulation;

  Scratch(std::int64_t rows, int width, int expansion)
      : hidden(matrix(rows, width)), alternate(matrix(rows, width)),
        normal(matrix(rows, width)), q(matrix(rows, width)),
        k(matrix(rows, width)), v(matrix(rows, width)),
        context(matrix(rows, width)), delta(matrix(rows, width)),
        expanded(matrix(rows, expansion)),
        modulation(block_modulation_parts * width) {}
};

class PreparedBlock {
public:
  PreparedBlock(const CpuFloat32DensePrimitiveExecutor &cpu, const Geometry &g,
                const BlockWeights &weights, const TensorHandle &caption,
                std::span<const float> bias, Scratch &s)
      : block_modulation_(data(weights.modulation.tensor())),
        cross_k_(matrix(caption.desc().shape[0], g.width)),
        cross_v_(matrix(caption.desc().shape[0], g.width)),
        norm_(Binding::input(s.hidden), Binding::output(s.normal),
              g.norm_epsilon),
        self_query_(project(s.normal, weights.self.query, s.q)),
        self_key_(project(s.normal, weights.self.key, s.k)),
        self_value_(project(s.normal, weights.self.value, s.v)),
        self_attention_(attend(s.q, s.k, s.v, s.context, g.heads)),
        self_output_(project(s.context, weights.self.output, s.delta)),
        self_residual_(add(s.hidden, s.delta, s.alternate)),
        cross_query_(project(s.alternate, weights.cross.query, s.q)),
        cross_attention_(
            attend(s.q, cross_k_, cross_v_, s.context, g.heads, bias)),
        cross_output_(project(s.context, weights.cross.output, s.delta)),
        cross_residual_(add(s.alternate, s.delta, s.hidden)),
        expand_(project(s.normal, weights.expand, s.expanded)),
        contract_(project(s.expanded, weights.contract, s.delta)) {
    cpu.execute(project(caption, weights.cross.key, cross_k_));
    cpu.execute(project(caption, weights.cross.value, cross_v_));
  }

  void run(const CpuFloat32DensePrimitiveExecutor &cpu, Scratch &s,
           std::span<const float> time, DenoiserTrace *observer,
           std::size_t block) {
    std::ranges::transform(time, block_modulation_, s.modulation.begin(),
                           [](float t, float weight) { return t + weight; });
    const std::size_t width = s.modulation.size() / block_modulation_parts;
    const auto part = [&](std::size_t index) {
      return std::span<const float>(s.modulation).subspan(index * width, width);
    };
    enum { SelfShift, SelfScale, SelfGate, FfnShift, FfnScale, FfnGate };

    cpu.execute(norm_);
    modulate(s.normal, part(SelfShift), part(SelfScale));
    cpu.execute(self_query_);
    cpu.execute(self_key_);
    cpu.execute(self_value_);
    cpu.execute(self_attention_);
    cpu.execute(self_output_);
    trace(observer, DenoiserStage::SelfAttention, s.delta, block);
    gate(s.delta, part(SelfGate));
    cpu.execute(self_residual_);

    // AdaLN-single cross-attention consumes the self residual directly.
    cpu.execute(cross_query_);
    cpu.execute(cross_attention_);
    cpu.execute(cross_output_);
    trace(observer, DenoiserStage::CrossAttention, s.delta, block);
    cpu.execute(cross_residual_);

    cpu.execute(norm_);
    modulate(s.normal, part(FfnShift), part(FfnScale));
    cpu.execute(expand_);
    std::ranges::transform(data(s.expanded), data(s.expanded).begin(),
                           cpu_float32_gelu_pytorch_tanh);
    cpu.execute(contract_);
    trace(observer, DenoiserStage::FeedForward, s.delta, block);
    gate(s.delta, part(FfnGate));
    cpu.execute(self_residual_);
    std::ranges::copy(data(s.alternate), data(s.hidden).begin());
    trace(observer, DenoiserStage::Block, s.hidden, block);
  }

private:
  std::span<const float> block_modulation_;
  TensorHandle cross_k_, cross_v_;
  Norm norm_;
  Linear self_query_, self_key_, self_value_;
  Attention self_attention_;
  Linear self_output_;
  Add self_residual_;
  Linear cross_query_;
  Attention cross_attention_;
  Linear cross_output_;
  Add cross_residual_;
  Linear expand_, contract_;
};

} // namespace

class CpuDenoiser::Impl {
public:
  Impl(std::shared_ptr<const ModelPackage> model, const Input &input)
      : model_(std::move(model)),
        grid_(geometry(model_), input.height, input.width),
        caption_(project_caption(cpu_, *model_, input)), time_(*model_),
        scratch_(grid_.count, g().width,
                 model_->blocks.front().expand.weight.tensor().desc().shape[0]),
        patch_rows_(matrix(grid_.count, g().input_channels * g().patch_size *
                                            g().patch_size)),
        projection_(project(patch_rows_, model_->patch, scratch_.hidden)),
        positions_(grid_.positions(scratch_.hidden.desc().element_count)),
        norm_out_(Binding::input(scratch_.hidden),
                  Binding::output(scratch_.normal), output_norm_epsilon),
        output_rows_(matrix(grid_.count, g().output_channels * g().patch_size *
                                             g().patch_size)),
        output_(project(scratch_.normal, model_->output, output_rows_)),
        predicted_(CpuImageShape{g().output_channels, grid_.height, grid_.width}
                       .elements()),
        output_modulation_(output_modulation_parts * g().width) {
    const auto bias =
        caption_bias(input.caption_mask, caption_.desc().shape[0]);
    for (const auto &weights : model_->blocks)
      blocks_.push_back(std::make_unique<PreparedBlock>(
          cpu_, g(), weights, caption_, bias, scratch_));
  }

  std::span<const float> predict(int timestep, std::span<const float> latent,
                                 DenoiserTrace *observer) {
    if (timestep < 0 || latent.size() != g().input_channels * grid_.pixels)
      throw std::invalid_argument("PixArt timestep or latent extent differs");
    grid_.patchify(latent, data(patch_rows_));
    cpu_.execute(projection_);
    auto hidden = data(scratch_.hidden);
    std::ranges::transform(hidden, positions_, hidden.begin(),
                           [](float a, float b) { return a + b; });
    trace(observer, DenoiserStage::PatchPosition, scratch_.hidden);
    trace(observer, DenoiserStage::CaptionProjection, caption_);
    time_.run(cpu_, timestep, observer);

    for (std::size_t block = 0; block < blocks_.size(); ++block)
      blocks_[block]->run(cpu_, scratch_, time_.modulation(), observer, block);

    cpu_.execute(norm_out_);
    const auto width = static_cast<std::size_t>(g().width);
    const auto weights = data(model_->output_modulation.tensor());
    auto affine = std::span<float>(output_modulation_);
    for (std::size_t i = 0; i < affine.size(); ++i)
      affine[i] = weights[i] + time_.embedded()[i % width];
    modulate(scratch_.normal, affine.first(width), affine.last(width));
    cpu_.execute(output_);
    grid_.unpatchify(data(output_rows_), predicted_);
    return predicted_;
  }

  static const Geometry &
  geometry(const std::shared_ptr<const ModelPackage> &model) {
    if (!model)
      throw std::invalid_argument("Missing PixArt model");
    return model->geometry;
  }

private:
  const Geometry &g() const { return model_->geometry; }

  std::shared_ptr<const ModelPackage> model_;
  Grid grid_;
  CpuFloat32DensePrimitiveExecutor cpu_;
  TensorHandle caption_;
  TimeEmbedding time_;
  Scratch scratch_;
  TensorHandle patch_rows_;
  Linear projection_;
  std::vector<float> positions_;
  Norm norm_out_;
  TensorHandle output_rows_;
  Linear output_;
  std::vector<float> predicted_, output_modulation_;
  std::vector<std::unique_ptr<PreparedBlock>> blocks_;
};

CpuDenoiser::CpuDenoiser(std::shared_ptr<const ModelPackage> model,
                         const Input &input)
    : impl_(std::make_unique<Impl>(std::move(model), input)) {}

CpuDenoiser::~CpuDenoiser() = default;

std::span<const float> CpuDenoiser::predict(int timestep,
                                            std::span<const float> latent,
                                            DenoiserTrace *observer) {
  // The returned view is valid until the next prediction on this invocation.
  return impl_->predict(timestep, latent, observer);
}

namespace {

CpuImageShape sampled_shape(const std::shared_ptr<const ModelPackage> &model,
                            const Input &input) {
  if (!model)
    throw std::invalid_argument("Missing PixArt model");
  const auto &g = model->geometry;
  if (g.output_channels != g.input_channels &&
      g.output_channels != 2 * static_cast<std::int64_t>(g.input_channels))
    throw std::invalid_argument(
        "PixArt DDIM needs one epsilon channel per latent channel");
  return {g.input_channels, input.height, input.width};
}

} // namespace

class CpuGeneration::Impl {
public:
  Impl(std::shared_ptr<const ModelPackage> model, const Input &input,
       diffusion::LinearDdimConfig scheduler, int steps)
      : shape_(sampled_shape(model, input)),
        state_(shape_.elements(), input.latent,
               diffusion::DdimSchedule::linear_leading(scheduler, steps)),
        denoiser_(std::move(model), input) {}

  diffusion::GenerationProgress advance(std::stop_token cancellation) {
    return state_.advance(
        cancellation,
        [&](std::span<const float> latent, int timestep) {
          // Optional learned variance follows epsilon in CHW order.
          return denoiser_.predict(timestep, latent).first(latent.size());
        },
        [&](std::vector<float> &&latent) {
          if (!std::ranges::all_of(latent,
                                   [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("PixArt produced a nonfinite latent");
          return Latent{shape_.channels, shape_.height, shape_.width,
                        std::move(latent)};
        });
  }

  std::optional<int> next_timestep() const noexcept {
    return state_.next_timestep();
  }
  std::optional<Latent> take_result() { return state_.take_result(); }

private:
  CpuImageShape shape_;
  diffusion::CpuDdimInvocation<Latent> state_;
  CpuDenoiser denoiser_;
};

CpuGeneration::CpuGeneration(std::shared_ptr<const ModelPackage> model,
                             const Input &input,
                             diffusion::LinearDdimConfig scheduler, int steps)
    : impl_(std::make_unique<Impl>(std::move(model), input, scheduler, steps)) {
}

CpuGeneration::~CpuGeneration() = default;

std::optional<int> CpuGeneration::next_timestep() const noexcept {
  return impl_->next_timestep();
}

diffusion::GenerationProgress
CpuGeneration::advance(std::stop_token cancellation) {
  return impl_->advance(cancellation);
}

std::optional<Latent> CpuGeneration::take_result() {
  return impl_->take_result();
}

} // namespace vulformer::pixart
