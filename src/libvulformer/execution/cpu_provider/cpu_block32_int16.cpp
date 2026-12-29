#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "core/checked/checked.hpp"
#include "core/cpu_isa_capabilities.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
std::size_t multiply(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::overflow_error("CPU block-32 INT16 extent overflows");
  return result.value();
}

// Exact integer quotient/remainder implements the accepted normal binary32
// scale. It is independent of host floating division and flush-to-zero mode.
float block_scale(float maximum) noexcept {
  if (maximum == 0.0F)
    return 0.0F;
  const auto bits = std::bit_cast<std::uint32_t>(maximum);
  auto exponent = bits >> 23;
  const auto significand = (bits & 0x007fffffU) | 0x00800000U;
  const auto shift = significand < 32639U * 512U ? 15U : 14U;
  if (exponent <= shift)
    return std::bit_cast<float>(0x00800000U);
  const auto first = significand / 32639U;
  const auto remainder = significand - first * 32639U;
  const auto low = remainder << shift;
  const auto tail = low / 32639U;
  const auto residual = low - tail * 32639U;
  auto rounded = (first << shift) + tail + (2U * residual > 32639U);
  exponent -= shift;
  if (rounded == 0x01000000U) {
    rounded >>= 1;
    ++exponent;
  }
  return std::bit_cast<float>((exponent << 23) | (rounded & 0x007fffffU));
}

std::int16_t round_code(float value, float scale) noexcept {
  const auto magnitude = std::min(std::abs(value / scale), 32639.0F);
  auto integer = static_cast<std::int32_t>(magnitude);
  const auto fraction = magnitude - static_cast<float>(integer);
  if (fraction > 0.5F || (fraction == 0.5F && (integer & 1)))
    ++integer;
  return static_cast<std::int16_t>(std::signbit(value) ? -integer : integer);
}

} // namespace

CpuBlock32Int16 convert_cpu_block32_int16(std::span<const float> input) noexcept {
  CpuBlock32Int16 result;
  std::array<float, 32> values{};
  float maximum = 0.0F;
  for (std::size_t lane = 0; lane < input.size(); ++lane) {
    const auto bits = std::bit_cast<std::uint32_t>(input[lane]) & 0x7fffffffU;
    if (bits >= 0x7f800000U) {
      result.scale = std::bit_cast<float>(0x7fc00000U);
      result.original_sum = result.scale;
      return result;
    }
    // Preserve the original affine correction's scalar addition order and
    // raw subnormals; only the integer-quantization representation flushes them.
    result.original_sum += input[lane];
    // Treat subnormals as zero even on hosts preserving denormal arithmetic.
    if (bits < 0x00800000U)
      continue;
    values[lane] = input[lane];
    maximum = std::max(maximum, std::bit_cast<float>(bits));
  }
  result.scale = block_scale(maximum);
  if (result.scale != 0.0F)
    for (std::size_t lane = 0; lane < input.size(); ++lane)
      result.values[lane] = round_code(values[lane], result.scale);
  return result;
}
CpuVnniCapabilities cpu_vnni_capabilities() noexcept {
  const auto host = CpuIsaCapabilities::execution();
  return {host.avx512f(), host.avx512bw(), host.avx512vnni()};
}

CpuBlock32Int16Plan::CpuBlock32Int16Plan(std::size_t rows, std::size_t columns)
    : rows_(rows), columns_(columns),
      blocks_per_row_(columns / 32 + (columns % 32 != 0)),
      block_count_(multiply(rows, blocks_per_row_)),
      bytes_(multiply(block_count_, sizeof(CpuBlock32Int16))) {
  if (!rows || !columns)
    throw std::invalid_argument("CPU block-32 INT16 geometry is empty");
}

std::vector<CpuBlock32Int16> CpuBlock32Int16Plan::allocate() const {
  return std::vector<CpuBlock32Int16>(block_count_);
}

CpuBlock32Int16Workspace::CpuBlock32Int16Workspace(CpuBlock32Int16Plan plan)
    : plan_(std::move(plan)), blocks_(plan_.allocate()) {}

std::span<const CpuBlock32Int16>
CpuBlock32Int16Workspace::convert(std::span<const float> input,
                                  std::size_t rows, std::size_t columns,
                                  std::size_t row_stride) {
  if (!rows || !columns || rows > plan_.rows() || columns > plan_.columns() ||
      row_stride < columns)
    throw std::invalid_argument("CPU block-32 INT16 workspace shape mismatch");
  const auto row_offset = multiply(rows - 1, row_stride);
  const auto extent = checked::try_add(row_offset, columns);
  if (!extent || input.size() < extent.value())
    throw std::invalid_argument("CPU block-32 INT16 input is too short");
  const auto row_blocks = columns / 32 + (columns % 32 != 0);
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t block = 0; block < row_blocks; ++block) {
      const auto begin = block * 32;
      blocks_[row * row_blocks + block] = convert_cpu_block32_int16(
          input.subspan(row * row_stride + begin,
                        std::min(columns - begin, std::size_t{32})));
    }
  return std::span<const CpuBlock32Int16>(blocks_).first(rows * row_blocks);
}
} // namespace vulformer
