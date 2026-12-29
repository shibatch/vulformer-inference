#include "execution/cpu_provider/cpu_float32_spatial.hpp"

#include "core/checked/checked.hpp"
#include "gemm_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace vulformer {
namespace {

// Pack only a tile into row-major GEMM scratch. Its size bounds the packing
// cost and storage independently of image area.
constexpr int convolution_tile_rows = 64;

int positive_product(int a, int b) {
  const auto result = checked::try_multiply(a, b);
  if (!result || a <= 0 || b <= 0)
    throw std::invalid_argument("Invalid spatial convolution matrix extent");
  return result.value();
}

std::size_t storage_extent(int a, int b) {
  const auto result = checked::try_multiply(static_cast<std::size_t>(a),
                                            static_cast<std::size_t>(b));
  if (!result)
    throw std::invalid_argument("Image storage extent overflows");
  return result.value();
}

int output_extent(int input, int kernel, int stride, int padding,
                  SpatialConvolutionDirection direction) {
  const auto twice_padding = 2 * static_cast<std::int64_t>(padding);
  const auto extent =
      direction == SpatialConvolutionDirection::Forward
          ? static_cast<std::int64_t>(input) + twice_padding - kernel
          : static_cast<std::int64_t>(input - 1) * stride - twice_padding +
                kernel;
  if (extent < 0)
    throw std::invalid_argument("Spatial convolution has no output positions");
  const auto result = checked::try_narrow<int>(
      direction == SpatialConvolutionDirection::Forward ? extent / stride + 1
                                                        : extent);
  if (!result || result.value() <= 0)
    throw std::invalid_argument("Invalid spatial convolution output extent");
  return result.value();
}

std::size_t pixels(CpuImageShape shape) {
  return static_cast<std::size_t>(shape.height) * shape.width;
}

} // namespace

std::size_t CpuImageShape::elements() const {
  if (channels <= 0)
    throw std::invalid_argument("Image shape requires positive channel count");
  return storage_extent(channels, positive_product(height, width));
}

void CpuSpatialConvolutionScratch::reserve(std::size_t inputs,
                                           std::size_t outputs) {
  inputs_.resize(std::max(inputs_.size(), inputs));
  outputs_.resize(std::max(outputs_.size(), outputs));
}

// Validate representability and tensor extents once before preparing any
// scratch or transposed weights. The borrowed forward weights stay immutable.
PreparedCpuFloat32SpatialConvolution::PreparedCpuFloat32SpatialConvolution(
    CpuImageShape input, std::span<const float> weights,
    std::span<const float> bias, int kernel, int stride, int padding,
    SpatialConvolutionDirection direction)
    : input_(input), weights_(weights), bias_(bias), kernel_(kernel),
      stride_(stride), padding_(padding), direction_(direction) {
  const auto output_channels = checked::try_narrow<int>(bias.size());
  if (!output_channels || kernel <= 0 || stride <= 0 || padding < 0)
    throw std::invalid_argument("Invalid spatial convolution parameters");
  input_.elements();
  output_ = {output_channels.value(),
             output_extent(input.height, kernel, stride, padding, direction),
             output_extent(input.width, kernel, stride, padding, direction)};
  output_.elements();

  const int taps = positive_product(kernel, kernel);
  const bool transposed = direction == SpatialConvolutionDirection::Transposed;
  matrix_inputs_ =
      transposed ? input.channels : positive_product(input.channels, taps);
  matrix_outputs_ =
      transposed ? positive_product(output_.channels, taps) : output_.channels;
  matrix_rows_ = static_cast<int>(pixels(transposed ? input_ : output_));
  if (weights.size() != storage_extent(matrix_inputs_, matrix_outputs_))
    throw std::invalid_argument("Spatial convolution weight extent differs");

  if (transposed) {
    reordered_weights_.resize(weights.size());
    for (int in = 0; in < matrix_inputs_; ++in) {
      for (int out = 0; out < matrix_outputs_; ++out) {
        reordered_weights_[static_cast<std::size_t>(out) * matrix_inputs_ +
                           in] =
            weights[static_cast<std::size_t>(in) * matrix_outputs_ + out];
      }
    }
  }
}

void PreparedCpuFloat32SpatialConvolution::reserve(
    CpuSpatialConvolutionScratch &scratch) const {
  const auto rows = std::min(convolution_tile_rows, matrix_rows_);
  scratch.reserve(storage_extent(rows, matrix_inputs_),
                  storage_extent(rows, matrix_outputs_));
}

// One row corresponds to an output position. The packing order matches the
// archive's contiguous input-channel/kernel-y/kernel-x ordering.
void PreparedCpuFloat32SpatialConvolution::pack_forward(
    int first_row, int rows, std::span<const float> input,
    float *packed) const {
  const auto input_pixels = pixels(input_);
  for (int row = first_row; row < first_row + rows; ++row) {
    const auto y0 =
        static_cast<std::int64_t>(row / output_.width) * stride_ - padding_;
    const auto x0 =
        static_cast<std::int64_t>(row % output_.width) * stride_ - padding_;
    for (int channel = 0; channel < input_.channels; ++channel) {
      const auto *plane = input.data() + channel * input_pixels;
      for (int ky = 0; ky < kernel_; ++ky) {
        const auto y = y0 + ky;
        if (y < 0 || y >= input_.height) {
          packed = std::fill_n(packed, kernel_, 0.0f);
          continue;
        }
        for (int kx = 0; kx < kernel_; ++kx) {
          const auto x = x0 + kx;
          *packed++ =
              x >= 0 && x < input_.width ? plane[y * input_.width + x] : 0.0f;
        }
      }
    }
  }
}

void PreparedCpuFloat32SpatialConvolution::pack_transposed(
    int first_row, int rows, std::span<const float> input,
    float *packed) const {
  const auto input_pixels = pixels(input_);
  for (int row = first_row; row < first_row + rows; ++row) {
    for (int channel = 0; channel < input_.channels; ++channel)
      *packed++ = input[channel * input_pixels + row];
  }
}

// Transposed convolution overlaps contributions from nearby input positions.
// One invocation consumes all its tiles in order before releasing its output.
void PreparedCpuFloat32SpatialConvolution::scatter_transposed(
    int first_row, int rows, const float *projected,
    std::span<float> output) const {
  const auto output_pixels = pixels(output_);
  for (int row = first_row; row < first_row + rows; ++row) {
    const auto y0 =
        static_cast<std::int64_t>(row / input_.width) * stride_ - padding_;
    const auto x0 =
        static_cast<std::int64_t>(row % input_.width) * stride_ - padding_;
    for (int channel = 0; channel < output_.channels; ++channel) {
      auto *plane = output.data() + channel * output_pixels;
      for (int ky = 0; ky < kernel_; ++ky) {
        const auto y = y0 + ky;
        for (int kx = 0; kx < kernel_; ++kx, ++projected) {
          const auto x = x0 + kx;
          if (y >= 0 && y < output_.height && x >= 0 && x < output_.width)
            plane[y * output_.width + x] += *projected;
        }
      }
    }
  }
}

void PreparedCpuFloat32SpatialConvolution::execute(
    std::span<const float> input, std::span<float> output,
    CpuSpatialConvolutionScratch &scratch) const {
  const auto tile_rows = std::min(convolution_tile_rows, matrix_rows_);
  if (input.size() != input_.elements() ||
      output.size() != output_.elements() ||
      scratch.inputs_.size() < storage_extent(tile_rows, matrix_inputs_) ||
      scratch.outputs_.size() < storage_extent(tile_rows, matrix_outputs_))
    throw std::invalid_argument("Spatial convolution extent differs from plan");

  const bool transposed = direction_ == SpatialConvolutionDirection::Transposed;
  if (transposed)
    std::ranges::fill(output, 0.0f);

  auto *gemm = get_gemm_backend(GemmBackendKind::Cpu);
  const auto output_pixels = pixels(output_);
  for (int first = 0; first < matrix_rows_;) {
    const int rows = std::min(tile_rows, matrix_rows_ - first);
    if (transposed)
      pack_transposed(first, rows, input, scratch.inputs_.data());
    else
      pack_forward(first, rows, input, scratch.inputs_.data());
    gemm->execute(
        {.output = scratch.outputs_.data(),
         .input = scratch.inputs_.data(),
         .weight = transposed ? reordered_weights_.data() : weights_.data(),
         .bias = transposed ? nullptr : bias_.data(),
         .n = matrix_inputs_,
         .d = matrix_outputs_,
         .b = rows,
         .label = {}});
    if (transposed) {
      scatter_transposed(first, rows, scratch.outputs_.data(), output);
    } else {
      for (int row = 0; row < rows; ++row) {
        for (int channel = 0; channel < output_.channels; ++channel) {
          output[channel * output_pixels + first + row] =
              scratch.outputs_[static_cast<std::size_t>(row) * matrix_outputs_ +
                               channel];
        }
      }
    }
    first += rows;
  }
  if (transposed) {
    for (std::size_t channel = 0; channel < bias_.size(); ++channel) {
      auto plane = output.subspan(channel * output_pixels, output_pixels);
      for (auto &value : plane)
        value += bias_[channel];
    }
  }
}

void cpu_float32_group_norm(std::span<const float> input,
                            std::span<float> output, CpuImageShape shape,
                            int groups, std::span<const float> weight,
                            std::span<const float> bias, float epsilon) {
  if (input.size() != shape.elements() || output.size() != input.size() ||
      weight.size() != static_cast<std::size_t>(shape.channels) ||
      bias.size() != weight.size() || groups <= 0 ||
      shape.channels % groups != 0 || !(epsilon > 0) || !std::isfinite(epsilon))
    throw std::invalid_argument("Invalid Float32 GroupNorm bindings");

  const auto plane_size = pixels(shape);
  const int group_channels = shape.channels / groups;
  const auto group_size = group_channels * plane_size;
  for (int first = 0; first < shape.channels; first += group_channels) {
    const auto group = input.subspan(first * plane_size, group_size);
    double sum = 0;
    for (const float value : group)
      sum += value;
    const double mean = sum / group_size;
    double squared = 0;
    for (const float value : group) {
      const double deviation = value - mean;
      squared += deviation * deviation;
    }
    const double inverse_stddev =
        1.0 / std::sqrt(squared / group_size + epsilon);
    for (int channel = first; channel < first + group_channels; ++channel) {
      const auto begin = channel * plane_size;
      for (std::size_t i = begin; i < begin + plane_size; ++i)
        output[i] = static_cast<float>((input[i] - mean) * inverse_stddev) *
                        weight[channel] +
                    bias[channel];
    }
  }
}

} // namespace vulformer
