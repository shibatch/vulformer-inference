#include "execution/cpu_provider/direct_mxfp4_cpu.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_block32_vnni.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

// Preserve the CPU adapter's existing error policy over canonical checked math.
std::size_t checked_mul(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::invalid_argument(
        "direct MXFP4 CPU binding identity or metadata mismatch");
  return result.value();
}

struct Range {
  std::uintptr_t begin;
  std::uintptr_t end;
};
Range range(const void *pointer, std::size_t bytes) {
  if (!pointer || !bytes)
    throw std::invalid_argument("direct MXFP4 CPU tensor range is invalid");
  const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
  const auto extent = checked::try_narrow<std::uintptr_t>(bytes);
  const auto end = extent ? checked::try_add(begin, extent.value())
                          : checked::Result<std::uintptr_t>::failure();
  if (!end)
    throw std::invalid_argument("direct MXFP4 CPU tensor range is invalid");
  return {begin, end.value()};
}
bool overlaps(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

const float *read_f32(const ModelExecutionTensorBinding &binding,
                      ModelExecutionTensorBindingRole role,
                      std::size_t elements) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto &storage = tensor.storage();
  const auto *host = storage ? std::as_const(*storage).host_ptr() : nullptr;
  if (binding.role() != role || tensor.desc().dtype != TensorDType::Float32 ||
      tensor.desc().element_count != elements ||
      tensor.desc().byte_size != checked_mul(elements, sizeof(float)) ||
      !storage || tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !storage->is_host_storage() || !storage->is_host_visible() ||
      (role == ModelExecutionTensorBindingRole::Output &&
       !storage->is_host_writable()) ||
      !host ||
      reinterpret_cast<std::uintptr_t>(host + tensor.offset_bytes()) %
              alignof(float) !=
          0)
    throw std::invalid_argument("direct MXFP4 CPU tensor binding is invalid");
  return reinterpret_cast<const float *>(host + tensor.offset_bytes());
}

float *write_f32(const ModelExecutionTensorBinding &binding,
                 std::size_t elements) {
  return const_cast<float *>(
      read_f32(binding, ModelExecutionTensorBindingRole::Output, elements));
}

} // namespace

void decode_direct_mxfp4_cpu_block(std::span<const std::uint8_t> blocks,
                                   std::span<const std::uint8_t> scale,
                                   std::span<float> decoded) {
  if (blocks.size() != 16 || scale.size() != 1 || decoded.size() != 32)
    throw std::invalid_argument("direct MXFP4 CPU block extent mismatch");
  mxfp4::decode_validated_block(blocks.data(), scale[0], decoded.data());
}

PreparedDirectMxfp4CpuProjection::PreparedDirectMxfp4CpuProjection(
    Mxfp4WeightBinding binding,
    const DirectMxfp4CpuProjectionRequest &r) noexcept
    : binding_(std::move(binding)), input_(r.input), bias_(r.bias),
      output_(r.output), observer_(r.observer), input_rows_(r.input_rows),
      input_row_stride_(r.input_row_stride),
      output_row_stride_(r.output_row_stride), n_begin_(r.n_begin),
      n_end_(r.n_end) {}

PreparedDirectMxfp4CpuProjection
prepare_direct_mxfp4_cpu_projection(Mxfp4WeightBinding binding,
                                    const DirectMxfp4CpuProjectionRequest &r) {
  if (!binding.is_valid() || !r.input_rows ||
      r.input_row_stride < binding.logical_k() ||
      r.output_row_stride < binding.logical_n() || r.n_begin >= r.n_end ||
      r.n_end > binding.logical_n() ||
      !checked::try_narrow<std::int64_t>(r.input_rows) ||
      !checked::try_narrow<std::int64_t>(r.input_row_stride) ||
      !checked::try_narrow<std::int64_t>(r.output_row_stride) ||
      !checked::try_narrow<std::int64_t>(binding.logical_n()))
    throw std::invalid_argument(
        "direct MXFP4 CPU projection geometry is invalid");
  const auto input_elements = checked_mul(r.input_rows, r.input_row_stride);
  const auto output_elements = checked_mul(r.input_rows, r.output_row_stride);
  const std::vector<std::int64_t> expected_input_shape{
      static_cast<std::int64_t>(r.input_rows),
      static_cast<std::int64_t>(r.input_row_stride)};
  const std::vector<std::int64_t> expected_output_shape{
      static_cast<std::int64_t>(r.input_rows),
      static_cast<std::int64_t>(r.output_row_stride)};
  if (r.input.tensor().desc().shape != expected_input_shape ||
      r.output.tensor().desc().shape != expected_output_shape ||
      (r.bias && r.bias->tensor().desc().shape !=
                     std::vector<std::int64_t>{
                         static_cast<std::int64_t>(binding.logical_n())}))
    throw std::invalid_argument("direct MXFP4 CPU tensor shape is invalid");
  const float *input =
      read_f32(r.input, ModelExecutionTensorBindingRole::Input, input_elements);
  float *output = write_f32(r.output, output_elements);
  const float *bias = nullptr;
  if (r.bias)
    bias = read_f32(*r.bias, ModelExecutionTensorBindingRole::Parameter,
                    binding.logical_n());
  const auto input_range =
      range(input, checked_mul(input_elements, sizeof(float)));
  const auto output_range =
      range(output, checked_mul(output_elements, sizeof(float)));
  if (overlaps(input_range, output_range) ||
      (bias &&
       (overlaps(range(bias, checked_mul(binding.logical_n(), sizeof(float))),
                 input_range) ||
        overlaps(range(bias, checked_mul(binding.logical_n(), sizeof(float))),
                 output_range))))
    throw std::invalid_argument("direct MXFP4 CPU tensor views overlap");
  const auto block_bytes = binding.block_container_bytes();
  const auto scale_bytes = binding.scale_container_bytes();
  const auto block_range = range(block_bytes.data(), block_bytes.size());
  const auto scale_range = range(scale_bytes.data(), scale_bytes.size());
  const auto bias_range =
      bias ? std::optional<Range>(
                 range(bias, checked_mul(binding.logical_n(), sizeof(float))))
           : std::nullopt;
  if (overlaps(output_range, range(block_bytes.data(), block_bytes.size())) ||
      overlaps(input_range, block_range) ||
      (bias_range && overlaps(*bias_range, block_range)) ||
      overlaps(output_range, scale_range) ||
      overlaps(input_range, scale_range) ||
      (bias_range && overlaps(*bias_range, scale_range)))
    throw std::invalid_argument("direct MXFP4 CPU tensor views overlap");
  return PreparedDirectMxfp4CpuProjection(std::move(binding), r);
}

namespace {
void execute_binding_unchecked(
    const Mxfp4WeightBinding &binding, const float *input,
    std::size_t input_rows, std::size_t input_row_stride, const float *bias,
    float *output, std::size_t output_row_stride, std::size_t n_begin,
    std::size_t n_end,
    const std::shared_ptr<DirectMxfp4CpuDecodeObserver> &observer) noexcept {
  const auto *blocks = binding.expert_blocks_data();
  const auto *scales = binding.expert_scales_data();
  const auto blocks_per_row = binding.blocks_per_row();
  const auto block_row_stride = blocks_per_row * 16;
  const auto scale_row_stride = blocks_per_row;
  std::array<float, 32> decoded{};
  for (std::size_t n = n_begin; n < n_end; ++n) {
    for (std::size_t m = 0; m < input_rows; ++m)
      output[m * output_row_stride + n] = bias ? bias[n] : 0.0F;
    const auto block_row = n * block_row_stride;
    const auto scale_row = n * scale_row_stride;
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      const auto block_offset = block_row + block * 16;
      const auto scale = scales[scale_row + block];
      if (scale == 0xffU)
        std::abort();
      const auto k_begin = block * 32;
      const auto lanes =
          std::min<std::size_t>(32, binding.logical_k() - k_begin);
      mxfp4::decode_validated_block(blocks + block_offset, scale,
                                    decoded.data());
      if (observer)
        observer->block_decodes.fetch_add(1, std::memory_order_relaxed);
      for (std::size_t m = 0; m < input_rows; ++m)
        for (std::size_t lane = 0; lane < lanes; ++lane)
          output[m * output_row_stride + n] +=
              input[m * input_row_stride + k_begin + lane] * decoded[lane];
    }
  }
}
} // namespace

void PreparedDirectMxfp4CpuProjection::execute() const noexcept {
  if (!binding_.is_valid())
    std::abort();
  const float *input = reinterpret_cast<const float *>(
      std::as_const(*input_.tensor().storage()).host_ptr() +
      input_.tensor().offset_bytes());
  float *output = reinterpret_cast<float *>(
      output_.tensor().storage()->host_ptr() + output_.tensor().offset_bytes());
  const float *bias =
      bias_ ? reinterpret_cast<const float *>(
                  std::as_const(*bias_->tensor().storage()).host_ptr() +
                  bias_->tensor().offset_bytes())
            : nullptr;
  execute_binding_unchecked(binding_, input, input_rows_, input_row_stride_,
                            bias, output, output_row_stride_, n_begin_, n_end_,
                            observer_);
}

std::size_t PreparedDirectMxfp4CpuProjection::n_begin() const noexcept {
  return n_begin_;
}
std::size_t PreparedDirectMxfp4CpuProjection::n_end() const noexcept {
  return n_end_;
}

class DirectMxfp4CpuPreparedGemmImpl final : public PreparedGemmImpl {
public:
  DirectMxfp4CpuPreparedGemmImpl(Mxfp4WeightBinding binding,
                                 std::shared_ptr<const float> bias,
                                 std::string label, bool vnni)
      : binding_(std::move(binding)), bias_(std::move(bias)),
        label_(std::move(label)), vnni_(vnni) {}

  void execute(const PreparedGemmExecutionRequest &request) const override {
    if (!request.input || !request.output || request.b <= 0)
      throw std::runtime_error("direct MXFP4 prepared GEMM request is invalid");
    if (vnni_) {
      const auto rows = static_cast<std::size_t>(request.b);
      CpuBlock32Int16Workspace workspace(
          CpuBlock32Int16Plan(rows, binding_.logical_k()));
      const auto converted = workspace.convert(
          {request.input, checked_mul(rows, binding_.logical_k())}, rows,
          binding_.logical_k(), binding_.logical_k());
      execute_n_range({request.output, request.input, rows,
                       binding_.logical_n(), 0, binding_.logical_n(),
                       converted});
      return;
    }
    execute_n_range({request.output, request.input,
                     static_cast<std::size_t>(request.b), binding_.logical_n(),
                     0, binding_.logical_n()});
  }
  void execute_n_range(
      const PreparedGemmNRangeExecutionRequest &request) const override {
    if (!binding_.is_valid() || !request.input || !request.output ||
        request.row_count == 0 ||
        request.output_row_stride < binding_.logical_n() ||
        request.n_begin >= request.n_end ||
        request.n_end > binding_.logical_n())
      ::vulformer::process_fatal_invariant("direct mxfp4 cpu invariant");
    if (vnni_) {
      const auto required = CpuBlock32Int16Plan(request.row_count,
                                               binding_.logical_k())
                                .block_count();
      if (request.converted_input.size() != required)
        throw std::invalid_argument("MXFP4 VNNI converted input is incomplete");
      execute_cpu_mxfp4_block32_vnni(binding_, request, bias_.get());
      return;
    }
    execute_binding_unchecked(binding_, request.input, request.row_count,
                              binding_.logical_k(), bias_.get(), request.output,
                              request.output_row_stride, request.n_begin,
                              request.n_end, {});
  }
  void execute_resident(
      const PreparedGemmResidentExecutionRequest &) const override {
    throw std::runtime_error(
        "direct MXFP4 prepared GEMM resident execution is unsupported");
  }
  int input_dim() const override {
    return static_cast<int>(binding_.logical_k());
  }
  int output_dim() const override {
    return static_cast<int>(binding_.logical_n());
  }
  GemmBackendKind backend_kind() const override { return GemmBackendKind::Cpu; }
  bool uses_cpu_block32_int16_input() const noexcept override { return vnni_; }
  const Place &place() const override {
    static const Place cpu = Place::local_cpu();
    return cpu;
  }
  const std::string &label() const override { return label_; }
  const float *borrowed_weight_data() const noexcept override {
    return reinterpret_cast<const float *>(binding_.expert_blocks_data());
  }
  const float *borrowed_bias_data() const noexcept override {
    return bias_.get();
  }
  std::size_t borrowed_weight_size_bytes() const noexcept override {
    return binding_.expert_blocks_bytes();
  }
  const void *borrowed_auxiliary_weight_data() const noexcept override {
    return binding_.expert_scales_data();
  }
  std::size_t borrowed_auxiliary_weight_size_bytes() const noexcept override {
    return binding_.expert_scales_bytes();
  }

private:
  Mxfp4WeightBinding binding_;
  std::shared_ptr<const float> bias_;
  std::string label_;
  bool vnni_ = false;
};

PreparedGemm prepare_direct_mxfp4_cpu_as_prepared_gemm(
    Mxfp4WeightBinding binding, std::shared_ptr<const float> bias,
    std::size_t bias_elements, std::string label, bool vnni) {
  if (!binding.is_valid() ||
      binding.logical_k() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      binding.logical_n() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      (!!bias != (bias_elements != 0)) ||
      (bias && bias_elements != binding.logical_n()) ||
      (vnni && !cpu_vnni_capabilities().supports_block32_int16()))
    throw std::invalid_argument(
        "direct MXFP4 prepared GEMM binding is invalid");
  return PreparedGemm(std::make_shared<const DirectMxfp4CpuPreparedGemmImpl>(
      std::move(binding), std::move(bias), std::move(label), vnni));
}

} // namespace vulformer
