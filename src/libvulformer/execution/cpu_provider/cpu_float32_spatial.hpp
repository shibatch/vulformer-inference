#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace vulformer {

// Host image operators use contiguous CHW tensors. The shape also checks
// the representable geometry of the row-oriented GEMM used by convolution.
struct CpuImageShape {
  int channels;
  int height;
  int width;

  std::size_t elements() const;
};

// Each execution context reserves the largest packing tile before submitting
// any convolution. The buffers can be lent to successive independent plans.
class CpuSpatialConvolutionScratch {
public:
  void reserve(std::size_t inputs, std::size_t outputs);

private:
  friend class PreparedCpuFloat32SpatialConvolution;
  std::vector<float> inputs_;
  std::vector<float> outputs_;
};

enum class SpatialConvolutionDirection { Forward, Transposed };

// The forward path retains its weights. The transposed path stores reordered
// weights for one matrix projection over each input pixel, then scatters its
// contributions. Both paths use the common host GEMM arithmetic. Each run
// borrows disjoint input and output storage until the final tile settles.
class PreparedCpuFloat32SpatialConvolution {
public:
  PreparedCpuFloat32SpatialConvolution(CpuImageShape input,
                                       std::span<const float> weights,
                                       std::span<const float> bias, int kernel,
                                       int stride, int padding,
                                       SpatialConvolutionDirection direction);

  CpuImageShape output_shape() const noexcept { return output_; }
  void reserve(CpuSpatialConvolutionScratch &scratch) const;
  void execute(std::span<const float> input, std::span<float> output,
               CpuSpatialConvolutionScratch &scratch) const;

private:
  void pack_forward(int first_row, int rows, std::span<const float> input,
                    float *packed) const;
  void pack_transposed(int first_row, int rows, std::span<const float> input,
                       float *packed) const;
  void scatter_transposed(int first_row, int rows, const float *projected,
                          std::span<float> output) const;

  CpuImageShape input_, output_;
  std::span<const float> weights_, bias_;
  int kernel_, stride_, padding_;
  SpatialConvolutionDirection direction_;
  int matrix_inputs_, matrix_outputs_, matrix_rows_;
  std::vector<float> reordered_weights_;
};

// GroupNorm reduces spatial positions and the channels of each group before
// applying the per-channel affine transform. Exact in-place use is supported.
void cpu_float32_group_norm(std::span<const float> input,
                            std::span<float> output, CpuImageShape shape,
                            int groups, std::span<const float> weight,
                            std::span<const float> bias, float epsilon);

} // namespace vulformer
