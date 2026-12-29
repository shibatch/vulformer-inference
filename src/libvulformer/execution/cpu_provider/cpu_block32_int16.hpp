#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vulformer {

// CPU storage of the accepted block-32 activation quantizer. Vulkan stores the
// same integers as signed high/low bytes; CPU VNNI consumes them directly.
struct CpuBlock32Int16 {
  float scale = 0.0F;
  std::array<std::int16_t, 32> values{};
  // Exact ordered sum of original F32 lanes, shared by affine K-format N jobs.
  // Quantized codes still use the accepted subnormal-to-zero rule.
  float original_sum = 0.0F;
};
static_assert(sizeof(CpuBlock32Int16) == 72);

// Converts one already bounded block (one to32 lanes). Shared by GEMM banks
// and stack-owned attention queries; this is the same accepted quantizer.
CpuBlock32Int16 convert_cpu_block32_int16(std::span<const float> input) noexcept;

struct CpuVnniCapabilities {
  bool avx512f = false;
  bool avx512bw = false;
  bool avx512vnni = false;
  bool supports_block32_int16() const noexcept {
    return avx512f && avx512bw && avx512vnni;
  }
};
CpuVnniCapabilities cpu_vnni_capabilities() noexcept;

class CpuBlock32Int16Plan {
public:
  CpuBlock32Int16Plan(std::size_t rows, std::size_t columns);
  std::size_t rows() const noexcept { return rows_; }
  std::size_t columns() const noexcept { return columns_; }
  std::size_t blocks_per_row() const noexcept { return blocks_per_row_; }
  std::size_t block_count() const noexcept { return block_count_; }
  std::size_t bytes() const noexcept { return bytes_; }
  std::vector<CpuBlock32Int16> allocate() const;

private:
  std::size_t rows_, columns_, blocks_per_row_, block_count_, bytes_;
};

// A physical claim retains this bank until all its disjoint N jobs settle.
// The owner may reuse it only after the existing claim completion protocol.
class CpuBlock32Int16Workspace {
public:
  explicit CpuBlock32Int16Workspace(CpuBlock32Int16Plan plan);
  std::span<const CpuBlock32Int16> convert(std::span<const float> input,
                                           std::size_t rows,
                                           std::size_t columns,
                                           std::size_t row_stride);
  const CpuBlock32Int16Plan &plan() const noexcept { return plan_; }

private:
  CpuBlock32Int16Plan plan_;
  std::vector<CpuBlock32Int16> blocks_;
};

} // namespace vulformer
