#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "core/process_fatal.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/cpu_provider/cpu_block32_vnni.hpp"
#include "execution/cpu_provider/four_bit_import_cpu.hpp"
#include "format/gguf/gguf_document.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vulformer {
namespace {

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *diagnostic) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument(diagnostic);
  return result.value();
}

using bytes::binary16;

int signed_byte(std::uint8_t value) noexcept {
  return value < 128U ? static_cast<int>(value) : static_cast<int>(value) - 256;
}

// GGUF's IQ4 nonlinear codebook is shared by NL and XS. Keep the serialized
// nibble order and scale algebra in this source-format decoder; GEMM and
// embedding gather continue to consume the same decoded block.
constexpr std::array<std::int8_t, 16> iq4_codebook{
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <PackedGgufWeightFormat Format>
void decode_block(const std::uint8_t *block, float *decoded) noexcept {
  if constexpr (Format == PackedGgufWeightFormat::F16) {
    decoded[0] = binary16(bytes::load_little_u16(
        std::span<const std::uint8_t, 2>(block, 2)));
  } else if constexpr (Format == PackedGgufWeightFormat::Q4_0) {
    std::array<std::int16_t, 32> codes;
    const float scale = decode_direct_packed_cpu_q4_0_codes(
        std::span<const std::uint8_t, 18>(block, 18), codes);
    for (std::size_t lane = 0; lane < 32; ++lane)
      decoded[lane] = scale * static_cast<float>(codes[lane]);
  } else if constexpr (Format == PackedGgufWeightFormat::Q8_0) {
    std::array<std::int16_t, 32> codes;
    const float scale = decode_direct_packed_cpu_q8_0_codes(
        std::span<const std::uint8_t, 34>(block, 34), codes);
    for (std::size_t lane = 0; lane < 32; ++lane)
      decoded[lane] = scale * static_cast<float>(codes[lane]);
  } else if constexpr (Format == PackedGgufWeightFormat::Q5_0) {
    std::array<std::int16_t, 32> codes;
    const auto scale = decode_direct_packed_cpu_q5_0_codes(
        std::span<const std::uint8_t, 22>(block, 22), codes);
    for (std::size_t lane = 0; lane < 32; ++lane)
      decoded[lane] = scale * static_cast<float>(codes[lane]);
  } else if constexpr (Format == PackedGgufWeightFormat::Q5_1) {
    std::array<std::int16_t, 32> codes;
    const auto [scale, minimum] = decode_direct_packed_cpu_q5_1_codes(
        std::span<const std::uint8_t, 24>(block, 24), codes);
    for (std::size_t lane = 0; lane < 32; ++lane)
      decoded[lane] = scale * static_cast<float>(codes[lane]) + minimum;
  } else if constexpr (Format == PackedGgufWeightFormat::Q3_K) {
    for (std::size_t subblock = 0; subblock < 8; ++subblock) {
      std::array<std::int16_t, 32> codes;
      const auto [first, second] = decode_direct_packed_cpu_q3_k_subblock(
          std::span<const std::uint8_t, 110>(block, 110), subblock, codes);
      for (std::size_t lane = 0; lane < 32; ++lane)
        decoded[subblock * 32 + lane] =
            (lane < 16 ? first : second) * static_cast<float>(codes[lane]);
    }
  } else if constexpr (Format == PackedGgufWeightFormat::IQ4_NL) {
    std::array<std::int16_t, 32> codes;
    const auto delta = decode_direct_packed_cpu_iq4_nl_codes(
        std::span<const std::uint8_t, 18>(block, 18), codes);
    for (std::size_t lane = 0; lane < 32; ++lane)
      decoded[lane] = delta * static_cast<float>(codes[lane]);
  } else if constexpr (Format == PackedGgufWeightFormat::IQ4_XS) {
    for (std::size_t subblock = 0; subblock < 8; ++subblock) {
      std::array<std::int16_t, 32> codes;
      const auto [delta, scale] = decode_direct_packed_cpu_iq4_xs_subblock(
          std::span<const std::uint8_t, 136>(block, 136), subblock, codes);
      for (std::size_t lane = 0; lane < 32; ++lane)
        decoded[subblock * 32 + lane] =
            delta * static_cast<float>(scale) * static_cast<float>(codes[lane]);
    }
  } else if constexpr (Format == PackedGgufWeightFormat::Q4_K) {
    for (std::size_t subblock = 0; subblock < 8; ++subblock) {
      std::array<std::int16_t, 32> codes;
      const auto [scale, minimum] = decode_direct_packed_cpu_q4_k_subblock(
          std::span<const std::uint8_t, 144>(block, 144), subblock, codes);
      for (std::size_t lane = 0; lane < 32; ++lane)
        decoded[subblock * 32 + lane] =
            scale * static_cast<float>(codes[lane]) - minimum;
    }
  } else if constexpr (Format == PackedGgufWeightFormat::Q5_K) {
    for (std::size_t subblock = 0; subblock < 8; ++subblock) {
      std::array<std::int16_t, 32> codes;
      const auto [scale, minimum] = decode_direct_packed_cpu_q5_k_subblock(
          std::span<const std::uint8_t, 176>(block, 176), subblock, codes);
      for (std::size_t lane = 0; lane < 32; ++lane)
        decoded[subblock * 32 + lane] =
            scale * static_cast<float>(codes[lane]) - minimum;
    }
  } else {
    for (std::size_t subblock = 0; subblock < 8; ++subblock) {
      std::array<std::int16_t, 32> codes;
      const auto [first, second] = decode_direct_packed_cpu_q6_k_subblock(
          std::span<const std::uint8_t, 210>(block, 210), subblock, codes);
      for (std::size_t lane = 0; lane < 32; ++lane)
        decoded[subblock * 32 + lane] =
            (lane < 16 ? first : second) * static_cast<float>(codes[lane]);
    }
  }
}

bytes::AddressRange address_range(const void *pointer, std::size_t size,
                                  const char *diagnostic) {
  if (!pointer || size == 0)
    throw std::invalid_argument(diagnostic);
  const auto range = bytes::try_address_range(pointer, size);
  if (!range)
    throw std::invalid_argument(diagnostic);
  return range.value();
}

const std::byte *readable_host_data(const ModelExecutionTensorBinding &binding,
                                    const char *diagnostic) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto &storage = std::as_const(*tensor.storage());
  if (tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !storage.is_host_visible() || !storage.host_ptr())
    throw std::invalid_argument(diagnostic);
  return storage.host_ptr() + tensor.offset_bytes();
}

std::byte *writable_host_data(const ModelExecutionTensorBinding &binding,
                              const char *diagnostic) {
  binding.validate();
  const auto &tensor = binding.tensor();
  if (tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !tensor.storage()->is_host_visible() ||
      !tensor.storage()->is_host_writable() || !tensor.storage()->host_ptr())
    throw std::invalid_argument(diagnostic);
  return tensor.storage()->host_ptr() + tensor.offset_bytes();
}

void require_float32_binding(const ModelExecutionTensorBinding &binding,
                             ModelExecutionTensorBindingRole role,
                             std::size_t elements, const char *diagnostic) {
  if (binding.role() != role ||
      binding.tensor().desc().dtype != TensorDType::Float32 ||
      binding.tensor().desc().element_count != elements ||
      binding.tensor().desc().byte_size !=
          checked_multiply(elements, sizeof(float), diagnostic))
    throw std::invalid_argument(diagnostic);
}

template <PackedGgufWeightFormat Format>
void execute_gemm(const std::uint8_t *payload, std::size_t physical_row_bytes,
                  std::size_t blocks_per_row, std::size_t logical_k,
                  const float *input, std::size_t input_rows,
                  std::size_t input_row_stride, const float *bias,
                  float *output, std::size_t output_row_stride,
                  std::size_t n_begin, std::size_t n_end,
                  bool bias_after_dot = false) noexcept {
  constexpr auto format = direct_packed_weight_geometry(Format).value();
  constexpr std::size_t block_values = format.block_values;
  constexpr std::size_t block_bytes = format.block_bytes;
  std::array<float, 256> decoded{};
  for (std::size_t n = n_begin; n < n_end; ++n) {
    for (std::size_t m = 0; m < input_rows; ++m)
      output[m * output_row_stride + n] =
          !bias_after_dot && bias ? bias[n] : 0.0F;
    const auto *row = payload + n * physical_row_bytes;
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      decode_block<Format>(row + block * block_bytes, decoded.data());
      const auto logical_begin = block * block_values;
      const auto valid_lanes =
          std::min(block_values, logical_k - logical_begin);
      for (std::size_t m = 0; m < input_rows; ++m) {
        float value = output[m * output_row_stride + n];
        const auto *input_row = input + m * input_row_stride + logical_begin;
        for (std::size_t lane = 0; lane < valid_lanes; ++lane)
          value = value + input_row[lane] * decoded[lane];
        output[m * output_row_stride + n] = value;
      }
    }
    if (bias_after_dot && bias)
      for (std::size_t m = 0; m < input_rows; ++m)
        output[m * output_row_stride + n] += bias[n];
  }
}

template <PackedGgufWeightFormat Format>
void execute_gather(const std::uint8_t *payload, std::size_t physical_row_bytes,
                    std::size_t blocks_per_row, std::size_t logical_k,
                    const std::int64_t *token_ids, std::size_t token_count,
                    const ModelExecutionTensorBinding &output,
                    std::size_t output_row_stride,
                    float decoded_value_scale) noexcept {
  constexpr auto format = direct_packed_weight_geometry(Format).value();
  constexpr std::size_t block_values = format.block_values;
  constexpr std::size_t block_bytes = format.block_bytes;
  std::array<float, 256> decoded{};
  for (std::size_t token = 0; token < token_count; ++token) {
    const auto *row = payload + static_cast<std::size_t>(token_ids[token]) *
                                    physical_row_bytes;
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      decode_block<Format>(row + block * block_bytes, decoded.data());
      const auto logical_begin = block * block_values;
      const auto valid_lanes =
          std::min(block_values, logical_k - logical_begin);
      for (std::size_t lane = 0; lane < valid_lanes; ++lane)
        store_cpu_activation(
            output, token * output_row_stride + logical_begin + lane,
            decoded[lane] * decoded_value_scale);
    }
  }
}

void validate_prepared_binding(const PackedGgufWeightBinding &binding) {
  if (!binding.is_valid() ||
      binding.role() == PackedGgufTensorRole::Normalization ||
      binding.logical_k() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      binding.logical_n() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument(
        "direct packed prepared GEMM binding is invalid");
}

} // namespace

float decode_direct_packed_cpu_q4_0_codes(
    std::span<const std::uint8_t, 18> block,
    std::span<std::int16_t, 32> codes) noexcept {
  const float scale = binary16(bytes::load_little_u16(block.first<2>()));
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const auto packed = block[2 + lane % 16];
    const auto low = lane < 16 ? packed & 15U : packed >> 4U;
    codes[lane] = static_cast<std::int16_t>(static_cast<int>(low) - 8);
  }
  return scale;
}

float decode_direct_packed_cpu_q5_0_codes(
    std::span<const std::uint8_t, 22> block,
    std::span<std::int16_t, 32> codes) noexcept {
  const float scale = binary16(bytes::load_little_u16(block.first<2>()));
  const auto high = bytes::load_little_u32(block.subspan<2, 4>());
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const auto low =
        lane < 16 ? block[6 + lane] & 15U : block[6 + lane - 16] >> 4U;
    codes[lane] = static_cast<std::int16_t>(
        int(low | (((high >> lane) & 1U) << 4U)) - 16);
  }
  return scale;
}

std::pair<float, float> decode_direct_packed_cpu_q5_1_codes(
    std::span<const std::uint8_t, 24> block,
    std::span<std::int16_t, 32> codes) noexcept {
  const float scale = binary16(bytes::load_little_u16(block.first<2>()));
  const float minimum =
      binary16(bytes::load_little_u16(block.subspan<2, 2>()));
  const auto high = bytes::load_little_u32(block.subspan<4, 4>());
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const auto low =
        lane < 16 ? block[8 + lane] & 15U : block[8 + lane - 16] >> 4U;
    codes[lane] = static_cast<std::int16_t>(
        low | static_cast<std::uint8_t>(((high >> lane) & 1U) << 4U));
  }
  return {scale, minimum};
}

float decode_direct_packed_cpu_q8_0_codes(
    std::span<const std::uint8_t, 34> block,
    std::span<std::int16_t, 32> codes) noexcept {
  const float scale = binary16(bytes::load_little_u16(block.first<2>()));
  for (std::size_t lane = 0; lane < 32; ++lane)
    codes[lane] = static_cast<std::int16_t>(signed_byte(block[2 + lane]));
  return scale;
}

std::pair<float, float> decode_direct_packed_cpu_q3_k_subblock(
    std::span<const std::uint8_t, 110> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept {
  const float delta = binary16(bytes::load_little_u16(block.subspan<108, 2>()));
  std::array<float, 2> scales{};
  for (std::size_t half = 0; half < 2; ++half) {
    const auto group = subblock * 2 + half;
    const auto low = (block[96 + group % 8] >> (4 * (group / 8))) & 15U;
    const auto high = (block[104 + group % 4] >> (2 * (group / 4))) & 3U;
    scales[half] = delta *
        static_cast<float>(static_cast<int>(low | (high << 4U)) - 32);
  }
  for (std::size_t within = 0; within < 32; ++within) {
    const auto lane = subblock * 32 + within;
    const auto low_byte = block[32 + (lane / 128) * 32 + lane % 32];
    const auto low = (low_byte >> (2 * ((lane / 32) % 4))) & 3U;
    const auto sign = (block[lane % 32] >> (lane / 32)) & 1U;
    codes[within] = static_cast<std::int16_t>(
        static_cast<int>(low) - (sign ? 0 : 4));
  }
  return {scales[0], scales[1]};
}

std::pair<float, float> decode_direct_packed_cpu_q6_k_subblock(
    std::span<const std::uint8_t, 210> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept {
  const float delta = binary16(bytes::load_little_u16(block.subspan<208, 2>()));
  std::array<float, 2> scales{};
  for (std::size_t half = 0; half < 2; ++half)
    scales[half] = delta * static_cast<float>(
        signed_byte(block[192 + subblock * 2 + half]));
  for (std::size_t within = 0; within < 32; ++within) {
    const auto lane = subblock * 32 + within;
    const auto half = lane / 128;
    const auto group = (lane % 128) / 32;
    const auto low_byte = block[half * 64 + (group % 2) * 32 + within];
    const auto low = group < 2 ? low_byte & 15U : low_byte >> 4U;
    const auto high = block[128 + half * 32 + within];
    codes[within] = static_cast<std::int16_t>(
        static_cast<int>(low | (((high >> (2U * group)) & 3U) << 4U)) - 32);
  }
  return {scales[0], scales[1]};
}

namespace {
std::pair<int, int> affine_k_scale_codes(const std::uint8_t *scales,
                                         std::size_t subblock) noexcept {
  if (subblock < 4)
    return {scales[subblock] & 63U, scales[subblock + 4] & 63U};
  const auto packed = scales[subblock + 4];
  const auto scale = (packed & 15U) |
                     ((scales[subblock - 4] >> 6U) << 4U);
  const auto minimum = (packed >> 4U) |
                       ((scales[subblock] >> 6U) << 4U);
  return {static_cast<int>(scale), static_cast<int>(minimum)};
}
} // namespace

std::pair<float, float> decode_direct_packed_cpu_q4_k_subblock(
    std::span<const std::uint8_t, 144> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept {
  const float delta = binary16(bytes::load_little_u16(block.first<2>()));
  const float minimum_delta =
      binary16(bytes::load_little_u16(block.subspan<2, 2>()));
  const auto [scale, minimum] =
      affine_k_scale_codes(block.data() + 4, subblock);
  for (std::size_t within = 0; within < 32; ++within) {
    const auto packed = block[16 + (subblock / 2) * 32 + within];
    codes[within] = static_cast<std::int16_t>(
        subblock % 2 == 0 ? packed & 15U : packed >> 4U);
  }
  return {delta * static_cast<float>(scale),
          minimum_delta * static_cast<float>(minimum)};
}

std::pair<float, float> decode_direct_packed_cpu_q5_k_subblock(
    std::span<const std::uint8_t, 176> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept {
  const float delta = binary16(bytes::load_little_u16(block.first<2>()));
  const float minimum_delta =
      binary16(bytes::load_little_u16(block.subspan<2, 2>()));
  const auto [scale, minimum] =
      affine_k_scale_codes(block.data() + 4, subblock);
  for (std::size_t within = 0; within < 32; ++within) {
    const auto packed = block[48 + (subblock / 2) * 32 + within];
    const auto low = subblock % 2 == 0 ? packed & 15U : packed >> 4U;
    const auto high = (block[16 + within] >> subblock) & 1U;
    codes[within] = static_cast<std::int16_t>(low | (high << 4U));
  }
  return {delta * static_cast<float>(scale),
          minimum_delta * static_cast<float>(minimum)};
}

float decode_direct_packed_cpu_iq4_nl_codes(
    std::span<const std::uint8_t, 18> block,
    std::span<std::int16_t, 32> codes) noexcept {
  const float delta = binary16(bytes::load_little_u16(block.first<2>()));
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const auto packed = block[2 + lane % 16];
    const auto code = lane < 16 ? packed & 15U : packed >> 4U;
    codes[lane] = iq4_codebook[code];
  }
  return delta;
}

std::pair<float, int> decode_direct_packed_cpu_iq4_xs_subblock(
    std::span<const std::uint8_t, 136> block, std::size_t subblock,
    std::span<std::int16_t, 32> codes) noexcept {
  const float delta = binary16(bytes::load_little_u16(block.first<2>()));
  const auto scale_high =
      bytes::load_little_u16(block.subspan<2, 2>());
  const auto low = (block[4 + subblock / 2] >> (4 * (subblock % 2))) & 15U;
  const auto high = (scale_high >> (2 * subblock)) & 3U;
  const auto scale = static_cast<int>(low | (high << 4U)) - 32;
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const auto packed = block[8 + subblock * 16 + lane % 16];
    const auto code = lane < 16 ? packed & 15U : packed >> 4U;
    codes[lane] = iq4_codebook[code];
  }
  return {delta, scale};
}

class DirectPackedCpuPreparedGemmImpl final : public PreparedGemmImpl {
public:
  DirectPackedCpuPreparedGemmImpl(PackedGgufWeightBinding binding,
                                  const float *bias, std::string label,
                                  bool vnni = false, std::size_t m8_n_tile = 8,
                                  bool bias_after_dot = false)
      : binding_(std::move(binding)), bias_(bias), label_(std::move(label)),
        vnni_(vnni), m8_n_tile_(m8_n_tile), bias_after_dot_(bias_after_dot) {}

  void execute(const PreparedGemmExecutionRequest &request) const override {
    if (!request.input || !request.output || request.b <= 0)
      throw std::runtime_error(
          "direct packed prepared GEMM request is invalid");
    if (vnni_) {
      const auto rows = static_cast<std::size_t>(request.b);
      const CpuBlock32Int16Plan plan(rows, binding_.logical_k());
      CpuBlock32Int16Workspace workspace(plan);
      const auto input_elements = checked_multiply(rows, binding_.logical_k(),
                                                   "CPU INT16 input extent");
      const auto converted =
          workspace.convert({request.input, input_elements}, rows,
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
    if (!request.input || !request.output || request.row_count == 0 ||
        request.output_row_stride < binding_.logical_n() ||
        request.n_begin >= request.n_end ||
        request.n_end > binding_.logical_n())
      throw std::runtime_error(
          "direct packed prepared GEMM N range is invalid");
    if (vnni_) {
      const auto blocks =
          CpuBlock32Int16Plan(request.row_count, binding_.logical_k())
              .block_count();
      if (request.converted_input.size() != blocks)
        throw std::invalid_argument(
            "CPU INT16 N job lacks its exact shared input");
      execute_cpu_block32_vnni(binding_, request, bias_, m8_n_tile_);
      return;
    }
    // Snapshot immutable geometry once; numerical dispatch does not inspect the
    // representation owner's private state or reconstruct source ranges.
    const auto format = binding_.format();
    const auto *payload = binding_.payload_data();
    const auto physical_row_bytes = binding_.physical_row_bytes();
    const auto blocks_per_row = binding_.blocks_per_row();
    const auto logical_k = binding_.logical_k();
    switch (format) {
    case PackedGgufWeightFormat::F16:
      execute_gemm<PackedGgufWeightFormat::F16>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q4_0:
      execute_gemm<PackedGgufWeightFormat::Q4_0>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q5_0:
      execute_gemm<PackedGgufWeightFormat::Q5_0>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q5_1:
      execute_gemm<PackedGgufWeightFormat::Q5_1>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q8_0:
      execute_gemm<PackedGgufWeightFormat::Q8_0>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q4_K:
      execute_gemm<PackedGgufWeightFormat::Q4_K>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q5_K:
      execute_gemm<PackedGgufWeightFormat::Q5_K>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q6_K:
      execute_gemm<PackedGgufWeightFormat::Q6_K>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::Q3_K:
      execute_gemm<PackedGgufWeightFormat::Q3_K>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::IQ4_NL:
      execute_gemm<PackedGgufWeightFormat::IQ4_NL>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::IQ4_XS:
      execute_gemm<PackedGgufWeightFormat::IQ4_XS>(
          payload, physical_row_bytes, blocks_per_row, logical_k, request.input,
          request.row_count, logical_k, bias_, request.output,
          request.output_row_stride, request.n_begin, request.n_end,
          bias_after_dot_);
      return;
    case PackedGgufWeightFormat::InternalFourBitPalette:
      throw std::logic_error("common palette must use its shared CPU GEMM");
    }
    ::vulformer::process_fatal_invariant("direct packed gguf cpu invariant");
  }

  void execute_resident(
      const PreparedGemmResidentExecutionRequest &) const override {
    throw std::runtime_error(
        "direct packed prepared GEMM resident execution is unsupported");
  }
  bool uses_cpu_block32_int16_input() const noexcept override { return vnni_; }
  int input_dim() const override {
    return static_cast<int>(binding_.logical_k());
  }
  int output_dim() const override {
    return static_cast<int>(binding_.logical_n());
  }
  GemmBackendKind backend_kind() const override { return GemmBackendKind::Cpu; }
  const Place &place() const override {
    static const Place cpu = Place::local_cpu();
    return cpu;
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
  PackedGgufWeightBinding binding_;
  const float *bias_ = nullptr;
  std::string label_;
  bool vnni_ = false;
  // Immutable diagnostic shape; arithmetic and converted-input ownership agree
  // for every width, so this does not create a new physical compatibility kind.
  std::size_t m8_n_tile_ = 8;
  bool bias_after_dot_ = false;
};

PreparedGemm
prepare_direct_packed_cpu_as_prepared_gemm(PackedGgufWeightBinding binding,
                                           std::string label) {
  return prepare_direct_packed_cpu_as_prepared_gemm(
      std::move(binding), nullptr, std::move(label));
}

PreparedGemm
prepare_direct_packed_cpu_as_prepared_gemm(PackedGgufWeightBinding binding,
                                           const float *bias, std::string label,
                                           bool bias_after_dot) {
  validate_prepared_binding(binding);
  if (binding.format() == PackedGgufWeightFormat::InternalFourBitPalette)
    return prepare_four_bit_cpu_row_slice_as_prepared_gemm(
        binding.four_bit_import_owner(), binding.four_bit_first_row(),
        binding.logical_n(), bias, std::move(label), bias_after_dot);
  return PreparedGemm(std::make_shared<const DirectPackedCpuPreparedGemmImpl>(
      std::move(binding), bias, std::move(label), false, 8, bias_after_dot));
}

PreparedGemm
prepare_direct_packed_cpu_vnni_gemm(PackedGgufWeightBinding binding,
                                    const float *bias, std::string label,
                                    ComputationMode mode,
                                    std::size_t m8_n_tile) {
  // Preserve the canonical binding validation, then narrow this diagnostic
  // consumer to its implemented arithmetic and actual host capabilities.
  validate_prepared_binding(binding);
  if (m8_n_tile < 1 || m8_n_tile > 12)
    throw std::invalid_argument("CPU block-32 M8 N tile must be 1..12");
  if (mode != ComputationMode::Performance ||
      (binding.format() != PackedGgufWeightFormat::Q5_0 &&
       binding.format() != PackedGgufWeightFormat::Q4_0 &&
       binding.format() != PackedGgufWeightFormat::Q8_0 &&
       binding.format() != PackedGgufWeightFormat::Q5_1 &&
       binding.format() != PackedGgufWeightFormat::Q3_K &&
       binding.format() != PackedGgufWeightFormat::Q6_K &&
       binding.format() != PackedGgufWeightFormat::Q4_K &&
       binding.format() != PackedGgufWeightFormat::Q5_K &&
       binding.format() != PackedGgufWeightFormat::IQ4_NL &&
       binding.format() != PackedGgufWeightFormat::IQ4_XS) ||
      !cpu_vnni_capabilities().supports_block32_int16())
    throw std::invalid_argument("CPU block-32 INT16 candidate is unavailable");
  return PreparedGemm(std::make_shared<const DirectPackedCpuPreparedGemmImpl>(
      std::move(binding), bias, std::move(label), true, m8_n_tile));
}

Q3CpuTensorPlacement q3_1_cpu_tensor_placement(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor) {
  if (!package)
    throw std::invalid_argument("Q3.1 inventory package owner is null");
  const auto view = package->bytes(tensor);
  if (tensor.classification == PackedGgufTensorClass::RetainedFloating) {
    if constexpr (std::endian::native != std::endian::little)
      throw std::invalid_argument(
          "Q3.1 retained Float32 requires a little-endian host");
    if (tensor.physical_format != "f32-le-v1" || tensor.ggml_type != 0 ||
        tensor.block_values != 1 || tensor.encoded_block_bytes != 4 ||
        tensor.logical_shape.empty() || tensor.logical_shape.front() == 0 ||
        tensor.logical_shape.front() > std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument(
          "Q3.1 retained Float32 tensor placement mismatch");
    const auto logical_k =
        static_cast<std::size_t>(tensor.logical_shape.front());
    std::size_t rows = 1;
    for (std::size_t index = 1; index < tensor.logical_shape.size(); ++index) {
      if (tensor.logical_shape[index] == 0 ||
          tensor.logical_shape[index] > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument(
            "Q3.1 retained Float32 tensor placement mismatch");
      rows = checked_multiply(
          rows, static_cast<std::size_t>(tensor.logical_shape[index]),
          "Q3.1 retained Float32 row count overflows");
    }
    const auto row_bytes = checked_multiply(
        logical_k, sizeof(float), "Q3.1 retained Float32 row size overflows");
    const auto payload_bytes = checked_multiply(
        rows, row_bytes, "Q3.1 retained Float32 payload size overflows");
    if (tensor.blocks_per_row != logical_k ||
        tensor.physical_row_bytes != row_bytes ||
        tensor.byte_size != payload_bytes ||
        view.bytes().size() != payload_bytes ||
        tensor.required_alignment == 0 ||
        (tensor.required_alignment & (tensor.required_alignment - 1)) != 0 ||
        tensor.storage_offset % tensor.required_alignment != 0 ||
        tensor.storage_offset % alignof(float) != 0)
      throw std::invalid_argument(
          "Q3.1 retained Float32 tensor placement mismatch");
    return Q3CpuTensorPlacement::ExistingFloat32Operation;
  }
  (void)direct_packed_weight_format(tensor.physical_format);
  if (tensor.role == PackedGgufTensorRole::TokenEmbedding)
    return Q3CpuTensorPlacement::PackedEmbeddingGather;
  if (tensor.role == PackedGgufTensorRole::AttentionProjection ||
      tensor.role == PackedGgufTensorRole::FfnProjection ||
      tensor.role == PackedGgufTensorRole::OutputProjection)
    return Q3CpuTensorPlacement::PackedGemm;
  throw std::invalid_argument("Q3.1 packed tensor role has no placement");
}

ModelExecutionTensorBinding bind_q3_1_retained_float32_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor) {
  if (q3_1_cpu_tensor_placement(package, tensor) !=
      Q3CpuTensorPlacement::ExistingFloat32Operation)
    throw std::invalid_argument(
        "Q3.1 tensor is not a retained Float32 operation");
  std::vector<std::int64_t> shape;
  shape.reserve(tensor.logical_shape.size());
  for (auto dimension = tensor.logical_shape.rbegin();
       dimension != tensor.logical_shape.rend(); ++dimension) {
    const auto converted = checked::try_narrow<std::int64_t>(*dimension);
    if (!converted)
      throw std::invalid_argument(
          "Q3.1 retained Float32 tensor shape is unrepresentable");
    shape.push_back(converted.value());
  }
  const auto source = package->storage_bytes().subspan(
      tensor.storage_offset, tensor.byte_size);
  auto owner = package->storage_owner();
  std::shared_ptr<void> retained(owner,
                                 const_cast<std::uint8_t *>(source.data()));
  auto storage = TensorStorage::make_host_read_only_external_view(
      Place::local_cpu(), TensorMemoryKind::HostPageable, std::move(retained),
      reinterpret_cast<const std::byte *>(source.data()), source.size());
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(TensorDesc::f32(std::move(shape)), std::move(storage), 0,
                   tensor.byte_size),
      tensor.name);
}

ModelExecutionTensorBinding bind_retained_gguf_float32_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor) {
  if (tensor.ggml_type == 0)
    return bind_q3_1_retained_float32_parameter(package, tensor);
  if (!package ||
      tensor.classification != PackedGgufTensorClass::RetainedFloating ||
      (tensor.ggml_type != 1 && tensor.ggml_type != 30) ||
      tensor.physical_format !=
          (tensor.ggml_type == 1 ? "gguf-f16-le-v1" : "gguf-bf16-le-v1") ||
      tensor.block_values != 1 || tensor.encoded_block_bytes != 2 ||
      tensor.logical_shape.empty())
    throw std::invalid_argument(
        "retained GGUF parameter is not F32, F16, or BF16");
  std::vector<std::int64_t> shape;
  shape.reserve(tensor.logical_shape.size());
  for (auto dimension = tensor.logical_shape.rbegin();
       dimension != tensor.logical_shape.rend(); ++dimension) {
    const auto converted = checked::try_narrow<std::int64_t>(*dimension);
    if (!converted || converted.value() <= 0)
      throw std::invalid_argument(
          "retained GGUF parameter shape is unrepresentable");
    shape.push_back(converted.value());
  }
  const auto desc = TensorDesc::f32(std::move(shape));
  const auto source = package->bytes(tensor).bytes();
  const auto expected_bytes = checked::try_multiply(
      desc.element_count, static_cast<std::size_t>(2));
  if (!expected_bytes || source.size() != expected_bytes.value())
    throw std::invalid_argument("retained GGUF F16/BF16 extent is invalid");
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  auto *output = reinterpret_cast<float *>(storage->host_ptr());
  // Small retained parameters use the same Float32 execution owner regardless
  // of whether their GGUF payload is IEEE binary16 or bfloat16.
  for (std::size_t index = 0; index < desc.element_count; ++index) {
    const auto bits = static_cast<std::uint16_t>(source[index * 2]) |
                      static_cast<std::uint16_t>(source[index * 2 + 1]) << 8U;
    output[index] =
        tensor.ggml_type == 1
            ? binary16(bits)
            : std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
  }
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), tensor.name);
}

void copy_direct_packed_cpu_weight_row(const PackedGgufWeightBinding &weight,
                                       std::size_t row,
                                       std::span<float> output) {
  if (!weight.is_valid())
    throw std::invalid_argument("packed CPU row source is invalid");
  if (row >= weight.logical_n() || output.size() != weight.logical_k())
    throw std::invalid_argument("packed CPU row extent is invalid");
  copy_direct_packed_cpu_weight_columns(weight, row, 0, output);
}

void copy_direct_packed_cpu_weight_columns(
    const PackedGgufWeightBinding &weight, std::size_t row,
    std::size_t column_begin, std::span<float> output) {
  if (!weight.is_valid())
    throw std::invalid_argument("packed CPU row source is invalid");
  if (row >= weight.logical_n() || output.empty() ||
      column_begin >= weight.logical_k() ||
      output.size() > weight.logical_k() - column_begin)
    throw std::invalid_argument("packed CPU column extent is invalid");
  if (weight.format() == PackedGgufWeightFormat::InternalFourBitPalette) {
    const auto owner = weight.four_bit_import_owner();
    for (std::size_t column = 0; column < output.size(); ++column)
      output[column] = owner->at(weight.four_bit_first_row() + row,
                                 column_begin + column);
    return;
  }
  // Decode at most one format block; the caller owns only its selected row.
  std::array<float, 256> decoded;
  if (weight.block_values() > decoded.size())
    throw std::logic_error("packed CPU row block exceeds format scratch");
  const auto end = column_begin + output.size();
  for (std::size_t block = column_begin / weight.block_values();
       block <= (end - 1) / weight.block_values(); ++block) {
    decode_direct_packed_cpu_block(
        weight.format(),
        std::span(weight.payload_data() + row * weight.physical_row_bytes() +
                      block * weight.encoded_block_bytes(),
                  weight.encoded_block_bytes()),
        std::span(decoded).first(weight.block_values()));
    const auto block_begin = block * weight.block_values();
    const auto first = std::max(column_begin, block_begin);
    const auto last =
        block_begin + std::min(end - block_begin, weight.block_values());
    std::copy_n(decoded.begin() + first - block_begin, last - first,
                output.data() + first - column_begin);
  }
}

ModelExecutionTensorBinding
materialize_direct_packed_cpu_weight(const PackedGgufWeightBinding &weight) {
  if (!weight.is_valid())
    throw std::invalid_argument("packed CPU matrix cache weight is invalid");
  const auto n = checked::try_narrow<std::int64_t>(weight.logical_n());
  const auto k = checked::try_narrow<std::int64_t>(weight.logical_k());
  if (!n || !k)
    throw std::overflow_error("packed CPU matrix cache shape overflows");
  const auto desc = TensorDesc::f32({n.value(), k.value()});
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  auto *output = reinterpret_cast<float *>(storage->host_ptr());
  for (std::size_t row = 0; row < weight.logical_n(); ++row)
    copy_direct_packed_cpu_weight_row(
        weight, row,
        std::span(output + row * weight.logical_k(), weight.logical_k()));
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage)),
      std::string(weight.tensor_name()));
}

ModelExecutionTensorBinding materialize_gguf_float32_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor) {
  if (tensor.classification == PackedGgufTensorClass::Packed)
    return materialize_direct_packed_cpu_weight(bind_packed_gguf_weight(
        make_packed_gguf_binding_request(package, tensor, tensor.role)));
  auto source = bind_retained_gguf_float32_parameter(package, tensor);
  if (tensor.ggml_type == 1 || tensor.ggml_type == 30)
    return source;
  const auto &desc = source.tensor().desc();
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  const auto *data = std::as_const(*source.tensor().storage()).host_ptr() +
                     source.tensor().offset_bytes();
  std::copy_n(data, desc.byte_size, storage->host_ptr());
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage)),
      std::string(source.source_name()));
}

void decode_direct_packed_cpu_block(PackedGgufWeightFormat format,
                                    std::span<const std::uint8_t> block,
                                    std::span<float> decoded) {
  const auto format_geometry = require_direct_packed_weight_geometry(format);
  if (block.size() != format_geometry.block_bytes)
    throw std::invalid_argument("direct packed CPU block extent mismatch");
  if (decoded.empty() || decoded.size() > format_geometry.block_values)
    throw std::invalid_argument("direct packed CPU decoded extent mismatch");
  std::array<float, 256> complete{};
  switch (format) {
  case PackedGgufWeightFormat::F16:
    decode_block<PackedGgufWeightFormat::F16>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q4_0:
    decode_block<PackedGgufWeightFormat::Q4_0>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q5_0:
    decode_block<PackedGgufWeightFormat::Q5_0>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q5_1:
    decode_block<PackedGgufWeightFormat::Q5_1>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q8_0:
    decode_block<PackedGgufWeightFormat::Q8_0>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q4_K:
    decode_block<PackedGgufWeightFormat::Q4_K>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q5_K:
    decode_block<PackedGgufWeightFormat::Q5_K>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q6_K:
    decode_block<PackedGgufWeightFormat::Q6_K>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::Q3_K:
    decode_block<PackedGgufWeightFormat::Q3_K>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::IQ4_NL:
    decode_block<PackedGgufWeightFormat::IQ4_NL>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::IQ4_XS:
    decode_block<PackedGgufWeightFormat::IQ4_XS>(block.data(), complete.data());
    break;
  case PackedGgufWeightFormat::InternalFourBitPalette:
    throw std::invalid_argument("common palette is not a GGUF source block");
  }
  std::copy_n(complete.begin(), decoded.size(), decoded.begin());
}

PreparedDirectPackedCpuGemm::PreparedDirectPackedCpuGemm(
    PackedGgufWeightBinding binding,
    const DirectPackedCpuGemmRequest &request) noexcept
    : binding_(std::move(binding)), input_(request.input), bias_(request.bias),
      output_(request.output), input_rows_(request.input_rows),
      input_row_stride_(request.input_row_stride),
      output_row_stride_(request.output_row_stride), n_begin_(request.n_begin),
      n_end_(request.n_end) {}

PreparedDirectPackedCpuGemm
prepare_direct_packed_cpu_gemm(PackedGgufWeightBinding binding,
                               const DirectPackedCpuGemmRequest &request) {
  if (!binding.is_valid())
    throw std::invalid_argument("direct packed CPU GEMM binding is invalid");
  if (binding.format() == PackedGgufWeightFormat::InternalFourBitPalette)
    throw PackedGgufRepresentationUnsupported(
        "common palette physical GEMM must use its shared CPU provider");
  if (binding.role() == PackedGgufTensorRole::TokenEmbedding ||
      binding.role() == PackedGgufTensorRole::Normalization ||
      binding.role() == PackedGgufTensorRole::RetainedFloatingOperation)
    throw std::invalid_argument("direct packed CPU GEMM tensor role mismatch");
  if (request.input_rows == 0 ||
      request.input_row_stride < binding.logical_k() ||
      request.output_row_stride < binding.logical_n() ||
      request.n_begin >= request.n_end || request.n_end > binding.logical_n())
    throw std::invalid_argument("direct packed CPU GEMM geometry is invalid");
  const auto input_elements =
      checked_multiply(request.input_rows, request.input_row_stride,
                       "direct packed CPU GEMM input extent overflows");
  const auto output_elements =
      checked_multiply(request.input_rows, request.output_row_stride,
                       "direct packed CPU GEMM output extent overflows");
  require_float32_binding(request.input, ModelExecutionTensorBindingRole::Input,
                          input_elements,
                          "direct packed CPU GEMM extent mismatch");
  require_float32_binding(
      request.output, ModelExecutionTensorBindingRole::Output, output_elements,
      "direct packed CPU GEMM extent mismatch");
  if (request.bias)
    require_float32_binding(
        *request.bias, ModelExecutionTensorBindingRole::Parameter,
        binding.logical_n(), "direct packed CPU GEMM extent mismatch");
  const auto *input = reinterpret_cast<const float *>(readable_host_data(
      request.input, "direct packed CPU GEMM input binding is invalid"));
  auto *output = reinterpret_cast<float *>(writable_host_data(
      request.output, "direct packed CPU GEMM output binding is invalid"));
  const auto *bias =
      request.bias ? reinterpret_cast<const float *>(readable_host_data(
                         *request.bias,
                         "direct packed CPU GEMM bias binding is invalid"))
                   : nullptr;
  const auto input_bytes =
      checked_multiply(input_elements, sizeof(float),
                       "direct packed CPU GEMM input byte extent overflows");
  const auto output_bytes =
      checked_multiply(output_elements, sizeof(float),
                       "direct packed CPU GEMM output byte extent overflows");
  const auto output_range = address_range(
      output, output_bytes, "direct packed CPU GEMM output range is invalid");
  const auto input_range = address_range(
      input, input_bytes, "direct packed CPU GEMM input range is invalid");
  if (bytes::ranges_overlap(output_range, input_range))
    throw std::invalid_argument("direct packed CPU GEMM output overlaps input");
  if (request.bias) {
    const auto bias_bytes =
        checked_multiply(binding.logical_n(), sizeof(float),
                         "direct packed CPU GEMM bias byte extent overflows");
    if (bytes::ranges_overlap(
            output_range,
            address_range(bias, bias_bytes,
                          "direct packed CPU GEMM bias range is invalid")))
      throw std::invalid_argument(
          "direct packed CPU GEMM output overlaps bias");
  }
  const auto storage = binding.package()->storage_bytes();
  if (bytes::ranges_overlap(
          output_range,
          address_range(storage.data(), storage.size(),
                        "direct packed CPU storage range is invalid")))
    throw std::invalid_argument(
        "direct packed CPU GEMM output overlaps immutable storage");
  const auto &tensor = binding.package()->tensor(std::string(binding.tensor_name()));
  const auto tensor_bytes = binding.package()->bytes(tensor).bytes();
  if (bytes::ranges_overlap(
          output_range,
          address_range(tensor_bytes.data(), tensor_bytes.size(),
                        "direct packed CPU tensor range is invalid")))
    throw std::invalid_argument(
        "direct packed CPU GEMM output overlaps immutable tensor");
  return PreparedDirectPackedCpuGemm(std::move(binding), request);
}

void PreparedDirectPackedCpuGemm::execute() const noexcept {
  if (!binding_.is_valid() || !input_.tensor().is_valid() ||
      !output_.tensor().is_valid() || input_rows_ == 0 || n_begin_ >= n_end_)
    std::abort();
  const auto &input_storage = std::as_const(*input_.tensor().storage());
  const auto *input = reinterpret_cast<const float *>(
      input_storage.host_ptr() + input_.tensor().offset_bytes());
  const auto *bias =
      bias_ ? reinterpret_cast<const float *>(
                  std::as_const(*bias_->tensor().storage()).host_ptr() +
                  bias_->tensor().offset_bytes())
            : nullptr;
  auto *output = reinterpret_cast<float *>(
      output_.tensor().storage()->host_ptr() + output_.tensor().offset_bytes());
  // Snapshot immutable geometry once; numerical dispatch does not inspect the
  // representation owner's private state or reconstruct source ranges.
  const auto format = binding_.format();
  const auto *payload = binding_.payload_data();
  const auto physical_row_bytes = binding_.physical_row_bytes();
  const auto blocks_per_row = binding_.blocks_per_row();
  const auto logical_k = binding_.logical_k();
  switch (format) {
  case PackedGgufWeightFormat::F16:
    execute_gemm<PackedGgufWeightFormat::F16>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q4_0:
    execute_gemm<PackedGgufWeightFormat::Q4_0>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q5_0:
    execute_gemm<PackedGgufWeightFormat::Q5_0>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q5_1:
    execute_gemm<PackedGgufWeightFormat::Q5_1>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q8_0:
    execute_gemm<PackedGgufWeightFormat::Q8_0>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q4_K:
    execute_gemm<PackedGgufWeightFormat::Q4_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q5_K:
    execute_gemm<PackedGgufWeightFormat::Q5_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q6_K:
    execute_gemm<PackedGgufWeightFormat::Q6_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::Q3_K:
    execute_gemm<PackedGgufWeightFormat::Q3_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::IQ4_NL:
    execute_gemm<PackedGgufWeightFormat::IQ4_NL>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::IQ4_XS:
    execute_gemm<PackedGgufWeightFormat::IQ4_XS>(
        payload, physical_row_bytes, blocks_per_row, logical_k, input,
        input_rows_, input_row_stride_, bias, output, output_row_stride_,
        n_begin_, n_end_);
    return;
  case PackedGgufWeightFormat::InternalFourBitPalette:
    std::abort(); // This physical GGUF-block API has no palette layout.
  }
  std::abort();
}

std::size_t PreparedDirectPackedCpuGemm::n_begin() const noexcept {
  return n_begin_;
}

std::size_t PreparedDirectPackedCpuGemm::n_end() const noexcept {
  return n_end_;
}

PreparedDirectPackedCpuEmbeddingGather::PreparedDirectPackedCpuEmbeddingGather(
    PackedGgufWeightBinding binding,
    const DirectPackedCpuEmbeddingGatherRequest &request) noexcept
    : binding_(std::move(binding)), token_ids_(request.token_ids),
      output_(request.output), output_row_stride_(request.output_row_stride),
      decoded_value_scale_(request.decoded_value_scale) {}

DirectPackedCpuTokenIdBinding::DirectPackedCpuTokenIdBinding(
    std::shared_ptr<TensorStorage> storage, std::size_t offset_bytes,
    std::size_t token_count)
    : storage_(std::move(storage)), offset_bytes_(offset_bytes),
      token_count_(token_count) {
  if (!storage_ || token_count_ == 0 ||
      storage_->place() != Place::local_cpu() ||
      storage_->memory_kind() != TensorMemoryKind::HostPageable ||
      !storage_->is_host_visible() || !std::as_const(*storage_).host_ptr() ||
      offset_bytes_ % alignof(std::int64_t) != 0)
    throw std::invalid_argument("direct packed CPU token binding is invalid");
  const auto bytes =
      checked_multiply(token_count_, sizeof(std::int64_t),
                       "direct packed CPU token binding extent overflows");
  if (offset_bytes_ > storage_->capacity_bytes() ||
      bytes > storage_->capacity_bytes() - offset_bytes_)
    throw std::invalid_argument(
        "direct packed CPU token binding range is invalid");
}

const std::shared_ptr<TensorStorage> &
DirectPackedCpuTokenIdBinding::storage() const noexcept {
  return storage_;
}

std::size_t DirectPackedCpuTokenIdBinding::offset_bytes() const noexcept {
  return offset_bytes_;
}

std::size_t DirectPackedCpuTokenIdBinding::token_count() const noexcept {
  return token_count_;
}

PreparedDirectPackedCpuEmbeddingGather
prepare_direct_packed_cpu_embedding_gather(
    PackedGgufWeightBinding binding,
    const DirectPackedCpuEmbeddingGatherRequest &request) {
  if (!binding.is_valid())
    throw std::invalid_argument(
        "direct packed CPU embedding binding is invalid");
  if (binding.role() != PackedGgufTensorRole::TokenEmbedding)
    throw std::invalid_argument(
        "direct packed CPU embedding tensor role mismatch");
  if (request.output_row_stride < binding.logical_k())
    throw std::invalid_argument(
        "direct packed CPU embedding geometry is invalid");
  const auto output_elements = checked_multiply(
      request.token_ids.token_count(), request.output_row_stride,
      "direct packed CPU embedding output extent overflows");
  const auto output_dtype = request.output.tensor().desc().dtype;
  const auto output_mode = activation_storage_mode_from_dtype(output_dtype);
  if (request.output.role() != ModelExecutionTensorBindingRole::Output ||
      request.output.tensor().desc().element_count != output_elements ||
      request.output.tensor().desc().byte_size !=
          checked_multiply(output_elements,
                           activation_storage_size(output_mode),
                           "direct packed CPU embedding output extent overflows"))
    throw std::invalid_argument(
        "direct packed CPU embedding output extent mismatch");
  const auto *token_ids = reinterpret_cast<const std::int64_t *>(
      std::as_const(*request.token_ids.storage()).host_ptr() +
      request.token_ids.offset_bytes());
  for (std::size_t index = 0; index < request.token_ids.token_count();
       ++index) {
    const auto token = token_ids[index];
    if (token < 0 || static_cast<std::uint64_t>(token) >= binding.logical_n())
      throw std::invalid_argument(
          "direct packed CPU embedding token ID is out of range");
  }
  auto *output = writable_host_data(
      request.output, "direct packed CPU embedding output binding is invalid");
  const auto output_bytes = request.output.tensor().desc().byte_size;
  const auto token_bytes = checked_multiply(
      request.token_ids.token_count(), sizeof(std::int64_t),
      "direct packed CPU embedding token byte extent overflows");
  const auto output_range =
      address_range(output, output_bytes,
                    "direct packed CPU embedding output range is invalid");
  if (bytes::ranges_overlap(
          output_range,
          address_range(token_ids, token_bytes,
                        "direct packed CPU embedding token range is invalid")))
    throw std::invalid_argument(
        "direct packed CPU embedding output overlaps token IDs");
  const auto storage = binding.package()->storage_bytes();
  if (bytes::ranges_overlap(
          output_range,
          address_range(storage.data(), storage.size(),
                        "direct packed CPU storage range is invalid")))
    throw std::invalid_argument(
        "direct packed CPU embedding output overlaps immutable storage");
  const auto &tensor = binding.package()->tensor(std::string(binding.tensor_name()));
  const auto tensor_bytes =
      binding.format() == PackedGgufWeightFormat::InternalFourBitPalette
          ? binding.package()->four_bit_import_view(tensor).bytes()
          : binding.package()->bytes(tensor).bytes();
  if (bytes::ranges_overlap(
          output_range,
          address_range(tensor_bytes.data(), tensor_bytes.size(),
                        "direct packed CPU tensor range is invalid")))
    throw std::invalid_argument(
        "direct packed CPU embedding output overlaps immutable tensor");
  return PreparedDirectPackedCpuEmbeddingGather(std::move(binding), request);
}

void PreparedDirectPackedCpuEmbeddingGather::execute() const noexcept {
  if (!binding_.is_valid() || !token_ids_.storage() ||
      token_ids_.token_count() == 0 || !output_.tensor().is_valid())
    std::abort();
  const auto *token_ids = reinterpret_cast<const std::int64_t *>(
      std::as_const(*token_ids_.storage()).host_ptr() +
      token_ids_.offset_bytes());
  if (binding_.format() == PackedGgufWeightFormat::InternalFourBitPalette) {
    execute_four_bit_cpu_embedding_gather_rows(
        *binding_.four_bit_import_owner(), binding_.four_bit_first_row(),
        binding_.logical_n(), {token_ids, token_ids_.token_count()}, output_,
        output_row_stride_, decoded_value_scale_);
    return;
  }
  // Snapshot immutable geometry once; numerical dispatch does not inspect the
  // representation owner's private state or reconstruct source ranges.
  const auto format = binding_.format();
  const auto *payload = binding_.payload_data();
  const auto physical_row_bytes = binding_.physical_row_bytes();
  const auto blocks_per_row = binding_.blocks_per_row();
  const auto logical_k = binding_.logical_k();
  switch (format) {
  case PackedGgufWeightFormat::F16:
    execute_gather<PackedGgufWeightFormat::F16>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q4_0:
    execute_gather<PackedGgufWeightFormat::Q4_0>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q5_0:
    execute_gather<PackedGgufWeightFormat::Q5_0>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q5_1:
    execute_gather<PackedGgufWeightFormat::Q5_1>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q8_0:
    execute_gather<PackedGgufWeightFormat::Q8_0>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q4_K:
    execute_gather<PackedGgufWeightFormat::Q4_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q5_K:
    execute_gather<PackedGgufWeightFormat::Q5_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q6_K:
    execute_gather<PackedGgufWeightFormat::Q6_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::Q3_K:
    execute_gather<PackedGgufWeightFormat::Q3_K>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::IQ4_NL:
    execute_gather<PackedGgufWeightFormat::IQ4_NL>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::IQ4_XS:
    execute_gather<PackedGgufWeightFormat::IQ4_XS>(
        payload, physical_row_bytes, blocks_per_row, logical_k, token_ids,
        token_ids_.token_count(), output_, output_row_stride_,
        decoded_value_scale_);
    return;
  case PackedGgufWeightFormat::InternalFourBitPalette:
    std::abort(); // This physical GGUF-block API has no palette layout.
  }
  std::abort();
}

} // namespace vulformer
