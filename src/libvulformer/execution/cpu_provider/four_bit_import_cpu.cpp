#include "execution/cpu_provider/four_bit_import_cpu.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t multiply(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::length_error("four-bit CPU operation extent overflows");
  return result.value();
}

void require_f32(const ModelExecutionTensorBinding &binding,
                 ModelExecutionTensorBindingRole role, std::size_t elements) {
  if (elements > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) ||
      !is_local_host_pageable_float32_binding(
          binding, role, TensorDesc::f32({static_cast<std::int64_t>(elements)})))
    throw std::invalid_argument("four-bit CPU physical Float32 binding is invalid");
}

const float *read_f32(const ModelExecutionTensorBinding &binding) {
  return reinterpret_cast<const float *>(
      std::as_const(*binding.tensor().storage()).host_ptr() +
      binding.tensor().offset_bytes());
}

float *write_f32(const ModelExecutionTensorBinding &binding) {
  return reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                   binding.tensor().offset_bytes());
}

void validate_token_ids(const DirectPackedCpuTokenIdBinding &tokens,
                        std::size_t row_count) {
  const auto *values = reinterpret_cast<const std::int64_t *>(
      std::as_const(*tokens.storage()).host_ptr() + tokens.offset_bytes());
  for (std::size_t index = 0; index < tokens.token_count(); ++index)
    if (values[index] < 0 ||
        static_cast<std::uint64_t>(values[index]) >= row_count)
      throw std::invalid_argument("four-bit CPU gather token ID is invalid");
}

void execute_gemm_rows(const four_bit_import::Owner &weight,
                       std::size_t first_row,
                       const float *input, std::size_t input_rows,
                       std::size_t input_row_stride, const float *bias,
                       float *output, std::size_t output_row_stride,
                       std::size_t n_begin, std::size_t n_end,
                       bool bias_after_dot) {
  const auto &layout = weight.plan().layout;
  std::array<float, 32> decoded{};
  for (std::size_t n = n_begin; n < n_end; ++n) {
    for (std::size_t m = 0; m < input_rows; ++m)
      output[m * output_row_stride + n] =
          bias && !bias_after_dot ? bias[n] : 0.0F;
    for (std::size_t group = 0; group < layout.groups_per_row; ++group) {
      const auto valid = weight.decode_group(first_row + n, group, decoded);
      const auto column = group * layout.group_width;
      for (std::size_t m = 0; m < input_rows; ++m) {
        auto value = output[m * output_row_stride + n];
        const auto *input_row = input + m * input_row_stride + column;
        for (std::size_t lane = 0; lane < valid; ++lane)
          value = value + input_row[lane] * decoded[lane];
        output[m * output_row_stride + n] = value;
      }
    }
    if (bias && bias_after_dot)
      for (std::size_t m = 0; m < input_rows; ++m)
        output[m * output_row_stride + n] += bias[n];
  }
}

class FourBitCpuPreparedGemmImpl final : public PreparedGemmImpl {
public:
  FourBitCpuPreparedGemmImpl(
      std::shared_ptr<const four_bit_import::Owner> weight,
      std::size_t first_row, std::size_t row_count, const float *bias,
      std::string label, bool bias_after_dot)
      : weight_(std::move(weight)), bias_(bias), label_(std::move(label)),
        bias_after_dot_(bias_after_dot), first_row_(first_row),
        row_count_(row_count) {}

  void execute(const PreparedGemmExecutionRequest &request) const override {
    if (!request.input || !request.output || request.b <= 0)
      throw std::invalid_argument("four-bit prepared CPU GEMM request is invalid");
    execute_gemm_rows(*weight_, first_row_, request.input,
                      static_cast<std::size_t>(request.b),
                      weight_->plan().layout.logical_k, bias_, request.output,
                      row_count_, 0, row_count_, bias_after_dot_);
  }

  void execute_n_range(
      const PreparedGemmNRangeExecutionRequest &request) const override {
    if (!request.input || !request.output || !request.row_count ||
        request.output_row_stride < row_count_ ||
        request.n_begin >= request.n_end ||
        request.n_end > row_count_ ||
        !request.converted_input.empty())
      throw std::invalid_argument("four-bit prepared CPU N job is invalid");
    execute_gemm_rows(*weight_, first_row_, request.input, request.row_count,
                      weight_->plan().layout.logical_k, bias_, request.output,
                      request.output_row_stride, request.n_begin, request.n_end,
                      bias_after_dot_);
  }

  void execute_resident(
      const PreparedGemmResidentExecutionRequest &) const override {
    throw std::invalid_argument(
        "four-bit CPU GEMM has no resident-device execution");
  }
  int input_dim() const override {
    return static_cast<int>(weight_->plan().layout.logical_k);
  }
  int output_dim() const override {
    return static_cast<int>(row_count_);
  }
  GemmBackendKind backend_kind() const override { return GemmBackendKind::Cpu; }
  const Place &place() const override {
    static const Place cpu = Place::local_cpu();
    return cpu;
  }
  const std::string &label() const override { return label_; }
  const float *borrowed_weight_data() const noexcept override {
    return reinterpret_cast<const float *>(weight_->bytes().data());
  }
  std::size_t borrowed_weight_size_bytes() const noexcept override {
    return weight_->bytes().size();
  }
  const float *borrowed_bias_data() const noexcept override { return bias_; }

private:
  std::shared_ptr<const four_bit_import::Owner> weight_;
  const float *bias_ = nullptr;
  std::string label_;
  bool bias_after_dot_ = false;
  std::size_t first_row_ = 0;
  std::size_t row_count_ = 0;
};

} // namespace

PreparedFourBitCpuGemm::PreparedFourBitCpuGemm(
    std::shared_ptr<const four_bit_import::Owner> weight,
    const FourBitCpuGemmRequest &request)
    : weight_(std::move(weight)), input_(request.input), bias_(request.bias),
      output_(request.output), input_rows_(request.input_rows),
      input_row_stride_(request.input_row_stride),
      output_row_stride_(request.output_row_stride), n_begin_(request.n_begin),
      n_end_(request.n_end) {}

PreparedFourBitCpuGemm prepare_four_bit_cpu_gemm(
    std::shared_ptr<const four_bit_import::Owner> weight,
    const FourBitCpuGemmRequest &request) {
  if (!weight || !request.input_rows ||
      request.input_row_stride < weight->plan().layout.logical_k ||
      request.output_row_stride < weight->plan().layout.rows ||
      request.n_begin >= request.n_end ||
      request.n_end > weight->plan().layout.rows)
    throw std::invalid_argument("four-bit CPU GEMM geometry is invalid");
  require_f32(request.input, ModelExecutionTensorBindingRole::Input,
              multiply(request.input_rows, request.input_row_stride));
  require_f32(request.output, ModelExecutionTensorBindingRole::Output,
              multiply(request.input_rows, request.output_row_stride));
  if (request.bias)
    require_f32(*request.bias, ModelExecutionTensorBindingRole::Parameter,
                weight->plan().layout.rows);
  if (model_execution_tensor_views_overlap(request.output.tensor(),
                                           request.input.tensor()) ||
      (request.bias && model_execution_tensor_views_overlap(
                           request.output.tensor(), request.bias->tensor())))
    throw std::invalid_argument("four-bit CPU GEMM output overlaps input");
  return PreparedFourBitCpuGemm(std::move(weight), request);
}

void PreparedFourBitCpuGemm::execute() const {
  const auto *input = read_f32(input_);
  const auto *bias = bias_ ? read_f32(*bias_) : nullptr;
  auto *output = write_f32(output_);
  execute_gemm_rows(*weight_, 0, input, input_rows_, input_row_stride_, bias,
                    output, output_row_stride_, n_begin_, n_end_, false);
}

PreparedGemm prepare_four_bit_cpu_as_prepared_gemm(
    std::shared_ptr<const four_bit_import::Owner> weight, const float *bias,
    std::string label, bool bias_after_dot) {
  const auto rows = weight ? weight->plan().layout.rows : 0;
  return prepare_four_bit_cpu_row_slice_as_prepared_gemm(
      std::move(weight), 0, rows, bias, std::move(label), bias_after_dot);
}

PreparedGemm prepare_four_bit_cpu_row_slice_as_prepared_gemm(
    std::shared_ptr<const four_bit_import::Owner> weight,
    std::size_t first_row, std::size_t row_count, const float *bias,
    std::string label, bool bias_after_dot) {
  if (!weight ||
      weight->plan().layout.logical_k >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      row_count >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      !row_count || first_row >= weight->plan().layout.rows ||
      row_count > weight->plan().layout.rows - first_row ||
      weight->plan().layout.rows >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("four-bit prepared CPU GEMM geometry is invalid");
  return PreparedGemm(std::make_shared<const FourBitCpuPreparedGemmImpl>(
      std::move(weight), first_row, row_count, bias, std::move(label),
      bias_after_dot));
}

PreparedFourBitCpuEmbeddingGather::PreparedFourBitCpuEmbeddingGather(
    std::shared_ptr<const four_bit_import::Owner> weight,
    const FourBitCpuEmbeddingGatherRequest &request)
    : weight_(std::move(weight)), token_ids_(request.token_ids),
      output_(request.output), output_row_stride_(request.output_row_stride),
      decoded_value_scale_(request.decoded_value_scale) {}

PreparedFourBitCpuEmbeddingGather prepare_four_bit_cpu_embedding_gather(
    std::shared_ptr<const four_bit_import::Owner> weight,
    const FourBitCpuEmbeddingGatherRequest &request) {
  if (!weight ||
      request.output_row_stride < weight->plan().layout.logical_k ||
      !std::isfinite(request.decoded_value_scale))
    throw std::invalid_argument("four-bit CPU gather geometry is invalid");
  require_f32(request.output, ModelExecutionTensorBindingRole::Output,
              multiply(request.token_ids.token_count(),
                       request.output_row_stride));
  validate_token_ids(request.token_ids, weight->plan().layout.rows);
  if (request.output.tensor().storage() == request.token_ids.storage()) {
    const auto output_begin = request.output.tensor().offset_bytes();
    const auto output_end = output_begin + request.output.tensor().desc().byte_size;
    const auto token_begin = request.token_ids.offset_bytes();
    const auto token_end = token_begin +
                           request.token_ids.token_count() * sizeof(std::int64_t);
    if (output_begin < token_end && token_begin < output_end)
      throw std::invalid_argument(
          "four-bit CPU gather output overlaps token IDs");
  }
  return PreparedFourBitCpuEmbeddingGather(std::move(weight), request);
}

void PreparedFourBitCpuEmbeddingGather::execute() const {
  const auto *tokens = reinterpret_cast<const std::int64_t *>(
      std::as_const(*token_ids_.storage()).host_ptr() +
      token_ids_.offset_bytes());
  execute_four_bit_cpu_embedding_gather_rows(
      *weight_, 0, weight_->plan().layout.rows,
      {tokens, token_ids_.token_count()}, output_, output_row_stride_,
      decoded_value_scale_);
}

void execute_four_bit_cpu_embedding_gather_rows(
    const four_bit_import::Owner &weight, std::size_t first_row,
    std::size_t row_count, std::span<const std::int64_t> tokens,
    const ModelExecutionTensorBinding &output, std::size_t output_row_stride,
    float decoded_value_scale) {
  const auto &layout = weight.plan().layout;
  if (!row_count || first_row >= layout.rows ||
      row_count > layout.rows - first_row ||
      output_row_stride < layout.logical_k ||
      !std::isfinite(decoded_value_scale))
    throw std::invalid_argument("four-bit CPU gather row geometry is invalid");
  std::array<float, 32> decoded{};
  for (std::size_t token = 0; token < tokens.size(); ++token) {
    if (tokens[token] < 0 ||
        static_cast<std::uint64_t>(tokens[token]) >= row_count)
      throw std::invalid_argument("four-bit CPU gather token ID is invalid");
    const auto row = static_cast<std::size_t>(tokens[token]);
    for (std::size_t group = 0; group < layout.groups_per_row; ++group) {
      const auto valid = weight.decode_group(first_row + row, group, decoded);
      const auto column = group * layout.group_width;
      for (std::size_t lane = 0; lane < valid; ++lane)
        store_cpu_activation(output,
                             token * output_row_stride + column + lane,
                             decoded[lane] * decoded_value_scale);
    }
  }
}

} // namespace vulformer
