#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/cpu_provider/direct_mxfp4_cpu.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"

#include "execution/physical_operation/physical_gemm_operation.hpp"

#include "model_utils.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

class TransformerBf16PreparedGemm final : public PreparedGemmImpl {
public:
  TransformerBf16PreparedGemm(TransformerBf16WeightBinding binding,
                              const float *bias, std::string label,
                              bool bias_after_dot)
      : binding_(std::move(binding)), bias_(bias), label_(std::move(label)),
        bias_after_dot_(bias_after_dot) {}

  void execute(const PreparedGemmExecutionRequest &request) const override {
    if (!request.output || !request.input || request.b <= 0)
      throw std::invalid_argument("retained BF16 GEMM request is invalid");
    execute_rows(request.output, request.input,
                 static_cast<std::size_t>(request.b), binding_.logical_n(), 0,
                 binding_.logical_n());
  }

  void execute_n_range(
      const PreparedGemmNRangeExecutionRequest &request) const override {
    if (!request.output || !request.input || !request.row_count ||
        request.output_row_stride < binding_.logical_n() ||
        request.n_begin >= request.n_end ||
        request.n_end > binding_.logical_n())
      throw std::invalid_argument("retained BF16 GEMM range is invalid");
    execute_rows(request.output, request.input, request.row_count,
                 request.output_row_stride, request.n_begin, request.n_end);
  }

  void execute_resident(
      const PreparedGemmResidentExecutionRequest &) const override {
    throw std::invalid_argument("retained BF16 resident GEMM is unsupported");
  }

  int input_dim() const override {
    return static_cast<int>(binding_.logical_k());
  }
  int output_dim() const override {
    return static_cast<int>(binding_.logical_n());
  }
  GemmBackendKind backend_kind() const override { return GemmBackendKind::Cpu; }
  const Place &place() const override {
    static const Place value = Place::local_cpu();
    return value;
  }
  const std::string &label() const override { return label_; }
  const float *borrowed_weight_data() const noexcept override {
    return reinterpret_cast<const float *>(binding_.payload_data());
  }
  std::size_t borrowed_weight_size_bytes() const noexcept override {
    return binding_.payload_bytes();
  }
  const float *borrowed_bias_data() const noexcept override { return bias_; }

private:
  void execute_rows(float *output, const float *input, std::size_t rows,
                    std::size_t output_stride, std::size_t n_begin,
                    std::size_t n_end) const noexcept {
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t n = n_begin; n < n_end; ++n) {
        float value = !bias_after_dot_ && bias_ ? bias_[n] : 0.0F;
        for (std::size_t k = 0; k < binding_.logical_k(); ++k)
          value += input[row * binding_.logical_k() + k] *
                   binding_.value(n * binding_.logical_k() + k);
        output[row * output_stride + n] =
            bias_after_dot_ && bias_ ? value + bias_[n] : value;
      }
  }

  TransformerBf16WeightBinding binding_;
  const float *bias_ = nullptr;
  std::string label_;
  bool bias_after_dot_;
};

} // namespace

void copy_transformer_cpu_weight_row(const TransformerWeightParameter &weight,
                                     std::size_t row, std::span<float> output) {
  if (row >= weight.logical_n() || output.size() != weight.logical_k())
    throw std::invalid_argument("Transformer CPU weight row extent is invalid");
  copy_transformer_cpu_weight_columns(weight, row, 0, output);
}

void copy_transformer_cpu_weight_columns(
    const TransformerWeightParameter &weight, std::size_t row,
    std::size_t column_begin, std::span<float> output) {
  if (row >= weight.logical_n() || output.empty() ||
      column_begin >= weight.logical_k() ||
      output.size() > weight.logical_k() - column_begin)
    throw std::invalid_argument(
        "Transformer CPU weight column extent is invalid");
  if (weight.is_packed()) {
    copy_direct_packed_cpu_weight_columns(weight.packed_binding(), row,
                                          column_begin, output);
  } else if (weight.is_bf16()) {
    for (std::size_t column = 0; column < output.size(); ++column)
      output[column] = weight.bf16_binding().value(row * weight.logical_k() +
                                                   column_begin + column);
  } else {
    const auto &binding = weight.float32_binding();
    binding.validate();
    const auto &tensor = weight.tensor();
    if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
        tensor.desc().dtype != TensorDType::Float32 ||
        tensor.place() != Place::local_cpu() ||
        !tensor.storage()->is_host_visible() ||
        !std::as_const(*tensor.storage()).host_ptr())
      throw std::invalid_argument(
          "Transformer CPU weight row source is invalid");
    const auto *data = reinterpret_cast<const float *>(
        std::as_const(*tensor.storage()).host_ptr() + tensor.offset_bytes());
    std::copy_n(data + row * weight.logical_k() + column_begin, output.size(),
                output.data());
  }
}

PhysicalStorageRange cpu_transformer_bf16_physical_range(
    const TransformerBf16WeightBinding &binding) {
  auto owner = binding.owner();
  std::shared_ptr<void> retained(
      owner, const_cast<std::uint8_t *>(binding.payload_data()));
  return {
      std::move(retained),
      reinterpret_cast<std::byte *>(
          const_cast<std::uint8_t *>(binding.payload_data())),
      0,
      binding.payload_bytes(),
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(owner.get())),
      PhysicalStorageKind::Host};
}

bool cpu_transformer_gemm_uses_block32_int16(
    const TransformerWeightParameter &weight,
    CpuTransformerGemmPolicy policy) noexcept {
  if (policy.retained_bias_after_dot ||
      policy.mode != ComputationMode::Performance ||
      policy.input == CpuPackedGemmInputPolicy::FloatingOnly ||
      !weight.is_packed() ||
      !cpu_vnni_capabilities().supports_block32_int16())
    return false;
  const auto format = weight.packed_binding().format();
  return format == PackedGgufWeightFormat::Q5_0 ||
         format == PackedGgufWeightFormat::Q4_0 ||
         format == PackedGgufWeightFormat::Q8_0 ||
         format == PackedGgufWeightFormat::Q5_1 ||
         format == PackedGgufWeightFormat::Q3_K ||
         format == PackedGgufWeightFormat::Q6_K ||
         format == PackedGgufWeightFormat::Q4_K ||
         format == PackedGgufWeightFormat::Q5_K ||
         format == PackedGgufWeightFormat::IQ4_NL ||
         format == PackedGgufWeightFormat::IQ4_XS;
}

bool cpu_mxfp4_gemm_uses_block32_int16(
    const Mxfp4WeightBinding &weight,
    CpuTransformerGemmPolicy policy) noexcept {
  // E2M1 half-unit codes and E8M0 scales qualify under the common block32
  // claim; correctness and explicit floating selection retain the decoder.
  return weight.is_valid() &&
         policy.mode == ComputationMode::Performance &&
         policy.input != CpuPackedGemmInputPolicy::FloatingOnly &&
         !policy.retained_bias_after_dot &&
         cpu_vnni_capabilities().supports_block32_int16();
}

PreparedGemm
prepare_transformer_cpu_gemm(const TransformerWeightParameter &weight,
                             std::string label) {
  return prepare_transformer_cpu_gemm(weight, std::nullopt, std::move(label));
}

PreparedGemm prepare_transformer_cpu_gemm(
    const TransformerWeightParameter &weight,
    const std::optional<ModelExecutionTensorBinding> &bias, std::string label,
    CpuTransformerGemmPolicy policy) {
  // All representations expose the same borrowed-bias GEMM contract so their
  // physical owner can apply bias before its single output-storage narrowing.
  const float *bias_data =
      bias ? reinterpret_cast<const float *>(
                 std::as_const(*bias->tensor().storage()).host_ptr() +
                 bias->tensor().offset_bytes())
           : nullptr;
  if (cpu_transformer_gemm_uses_block32_int16(weight, policy))
    return prepare_direct_packed_cpu_vnni_gemm(
        weight.packed_binding(), bias_data, std::move(label), policy.mode);
  if (weight.is_packed())
    return prepare_direct_packed_cpu_as_prepared_gemm(
        weight.packed_binding(), bias_data, std::move(label),
        policy.retained_bias_after_dot);
  if (weight.is_bf16()) {
    return PreparedGemm(std::make_shared<const TransformerBf16PreparedGemm>(
        weight.bf16_binding(), bias_data, std::move(label),
        policy.retained_bias_after_dot));
  }
  PreparedGemmSpec spec;
  spec.place = Place::local_cpu();
  spec.backend_kind = GemmBackendKind::Cpu;
  spec.weight_source =
      WeightSource::borrowed_host_pointer(reinterpret_cast<const float *>(
          static_cast<const TensorStorage &>(*weight.tensor().storage())
              .host_ptr() +
          weight.tensor().offset_bytes()));
  spec.bias_source =
      bias
          ? WeightSource::borrowed_host_pointer(reinterpret_cast<const float *>(
                static_cast<const TensorStorage &>(*bias->tensor().storage())
                    .host_ptr() +
                bias->tensor().offset_bytes()))
          : WeightSource::none();
  spec.input_dim = to_int_checked(weight.logical_k());
  spec.output_dim = to_int_checked(weight.logical_n());
  spec.label = std::move(label);
  spec.cpu_bias_initial_accumulator = policy.float32_bias_initial_accumulator;
  return PreparedGemm::prepare(spec);
}

PreparedGemm prepare_transformer_cpu_gemm(
    const Mxfp4WeightBinding &weight,
    const std::optional<ModelExecutionTensorBinding> &bias, std::string label,
    CpuTransformerGemmPolicy policy) {
  std::shared_ptr<const float> retained_bias;
  std::size_t elements = 0;
  if (bias) {
    bias->validate();
    const auto &tensor = bias->tensor();
    if (bias->role() != ModelExecutionTensorBindingRole::Parameter ||
        tensor.desc().dtype != TensorDType::Float32 ||
        tensor.place() != Place::local_cpu() ||
        !tensor.storage()->is_host_visible())
      throw std::invalid_argument("MXFP4 CPU bias binding is invalid");
    const auto *data = std::as_const(*tensor.storage()).host_ptr();
    if (!data)
      throw std::invalid_argument("MXFP4 CPU bias storage is absent");
    retained_bias = std::shared_ptr<const float>(
        tensor.storage(),
        reinterpret_cast<const float *>(data + tensor.offset_bytes()));
    elements = tensor.desc().element_count;
  }
  return prepare_direct_mxfp4_cpu_as_prepared_gemm(
      weight, std::move(retained_bias), elements, std::move(label),
      cpu_mxfp4_gemm_uses_block32_int16(weight, policy));
}

} // namespace vulformer
