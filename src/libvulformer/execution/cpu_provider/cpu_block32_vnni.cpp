#include "execution/cpu_provider/cpu_block32_vnni.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "representation/mxfp4/mxfp4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if (defined(__i386__) || defined(__x86_64__)) &&                              \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VULFORMER_CPU_BLOCK32_VNNI 1
#endif

namespace vulformer {
namespace {
#ifdef VULFORMER_CPU_BLOCK32_VNNI
std::int32_t pair(std::int16_t low, std::int16_t high) noexcept {
  return std::bit_cast<std::int32_t>(
      std::uint32_t(std::uint16_t(low)) |
      (std::uint32_t(std::uint16_t(high)) << 16));
}

// Store one complete M8 column without changing the caller's row padding.
__attribute__((target("avx512f,avx512bw,avx512vnni"), always_inline)) inline void
store_m8_column(__m512 sum, float bias, float *output, std::size_t stride) {
  std::array<float, 8> values;
  _mm512_mask_storeu_ps(values.data(), 0xff,
                       _mm512_add_ps(sum, _mm512_set1_ps(bias)));
  output[0 * stride] = values[0];
  output[1 * stride] = values[1];
  output[2 * stride] = values[2];
  output[3 * stride] = values[3];
  output[4 * stride] = values[4];
  output[5 * stride] = values[5];
  output[6 * stride] = values[6];
  output[7 * stride] = values[7];
}

// M8/N interior: each named accumulator is one vector, with M in the low
// eight INT32 lanes. N is selected once outside this body; constexpr guards
// remove unused columns and the sixteen K pairs are fully unrolled. Decode
// remains canonical and transient, with the same ordered FP32 block scaling.
template <std::size_t Columns>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void
q5_0_m8(const PackedGgufWeightBinding &weight,
         const PreparedGemmNRangeExecutionRequest &request,
         const float *bias, std::size_t full_n_end) {
  static_assert(Columns >= 1 && Columns <= 12);
  const auto blocks = weight.blocks_per_row();
  const auto input = request.converted_input;
  for (auto n = request.n_begin; n < full_n_end; n += Columns) {
    auto sum0 = _mm512_setzero_ps();
    auto sum1 = _mm512_setzero_ps();
    auto sum2 = _mm512_setzero_ps();
    auto sum3 = _mm512_setzero_ps();
    auto sum4 = _mm512_setzero_ps();
    auto sum5 = _mm512_setzero_ps();
    auto sum6 = _mm512_setzero_ps();
    auto sum7 = _mm512_setzero_ps();
    auto sum8 = _mm512_setzero_ps();
    auto sum9 = _mm512_setzero_ps();
    auto sum10 = _mm512_setzero_ps();
    auto sum11 = _mm512_setzero_ps();
    for (std::size_t block = 0; block < blocks; ++block) {
      const auto &a0 = input[0 * blocks + block];
      const auto &a1 = input[1 * blocks + block];
      const auto &a2 = input[2 * blocks + block];
      const auto &a3 = input[3 * blocks + block];
      const auto &a4 = input[4 * blocks + block];
      const auto &a5 = input[5 * blocks + block];
      const auto &a6 = input[6 * blocks + block];
      const auto &a7 = input[7 * blocks + block];
      std::array<std::int16_t, 32> w0;
      float scale0 = 0;
      if constexpr (Columns > 0)
        scale0 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 0) * weight.physical_row_bytes() +
                    block * 22, 22), w0);
      std::array<std::int16_t, 32> w1;
      float scale1 = 0;
      if constexpr (Columns > 1)
        scale1 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 1) * weight.physical_row_bytes() +
                    block * 22, 22), w1);
      std::array<std::int16_t, 32> w2;
      float scale2 = 0;
      if constexpr (Columns > 2)
        scale2 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 2) * weight.physical_row_bytes() +
                    block * 22, 22), w2);
      std::array<std::int16_t, 32> w3;
      float scale3 = 0;
      if constexpr (Columns > 3)
        scale3 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 3) * weight.physical_row_bytes() +
                    block * 22, 22), w3);
      std::array<std::int16_t, 32> w4;
      float scale4 = 0;
      if constexpr (Columns > 4)
        scale4 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 4) * weight.physical_row_bytes() +
                    block * 22, 22), w4);
      std::array<std::int16_t, 32> w5;
      float scale5 = 0;
      if constexpr (Columns > 5)
        scale5 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 5) * weight.physical_row_bytes() +
                    block * 22, 22), w5);
      std::array<std::int16_t, 32> w6;
      float scale6 = 0;
      if constexpr (Columns > 6)
        scale6 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 6) * weight.physical_row_bytes() +
                    block * 22, 22), w6);
      std::array<std::int16_t, 32> w7;
      float scale7 = 0;
      if constexpr (Columns > 7)
        scale7 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 7) * weight.physical_row_bytes() +
                    block * 22, 22), w7);
      std::array<std::int16_t, 32> w8;
      float scale8 = 0;
      if constexpr (Columns > 8)
        scale8 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 8) * weight.physical_row_bytes() +
                    block * 22, 22), w8);
      std::array<std::int16_t, 32> w9;
      float scale9 = 0;
      if constexpr (Columns > 9)
        scale9 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 9) * weight.physical_row_bytes() +
                    block * 22, 22), w9);
      std::array<std::int16_t, 32> w10;
      float scale10 = 0;
      if constexpr (Columns > 10)
        scale10 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 10) * weight.physical_row_bytes() +
                    block * 22, 22), w10);
      std::array<std::int16_t, 32> w11;
      float scale11 = 0;
      if constexpr (Columns > 11)
        scale11 = decode_direct_packed_cpu_q5_0_codes(
            std::span<const std::uint8_t, 22>(
                weight.payload_data() + (n + 11) * weight.physical_row_bytes() +
                    block * 22, 22), w11);
      auto dot0 = _mm512_setzero_si512();
      auto dot1 = _mm512_setzero_si512();
      auto dot2 = _mm512_setzero_si512();
      auto dot3 = _mm512_setzero_si512();
      auto dot4 = _mm512_setzero_si512();
      auto dot5 = _mm512_setzero_si512();
      auto dot6 = _mm512_setzero_si512();
      auto dot7 = _mm512_setzero_si512();
      auto dot8 = _mm512_setzero_si512();
      auto dot9 = _mm512_setzero_si512();
      auto dot10 = _mm512_setzero_si512();
      auto dot11 = _mm512_setzero_si512();
#pragma GCC unroll 16
      for (std::size_t k = 0; k < 16; ++k) {
        const auto a = _mm512_setr_epi32(
            pair(a0.values[2 * k], a0.values[2 * k + 1]),
            pair(a1.values[2 * k], a1.values[2 * k + 1]),
            pair(a2.values[2 * k], a2.values[2 * k + 1]),
            pair(a3.values[2 * k], a3.values[2 * k + 1]),
            pair(a4.values[2 * k], a4.values[2 * k + 1]),
            pair(a5.values[2 * k], a5.values[2 * k + 1]),
            pair(a6.values[2 * k], a6.values[2 * k + 1]),
            pair(a7.values[2 * k], a7.values[2 * k + 1]),
            0, 0, 0, 0, 0, 0, 0, 0);
        if constexpr (Columns > 0)
          dot0 = _mm512_dpwssd_epi32(
              dot0, a, _mm512_set1_epi32(pair(w0[2 * k], w0[2 * k + 1])));
        if constexpr (Columns > 1)
          dot1 = _mm512_dpwssd_epi32(
              dot1, a, _mm512_set1_epi32(pair(w1[2 * k], w1[2 * k + 1])));
        if constexpr (Columns > 2)
          dot2 = _mm512_dpwssd_epi32(
              dot2, a, _mm512_set1_epi32(pair(w2[2 * k], w2[2 * k + 1])));
        if constexpr (Columns > 3)
          dot3 = _mm512_dpwssd_epi32(
              dot3, a, _mm512_set1_epi32(pair(w3[2 * k], w3[2 * k + 1])));
        if constexpr (Columns > 4)
          dot4 = _mm512_dpwssd_epi32(
              dot4, a, _mm512_set1_epi32(pair(w4[2 * k], w4[2 * k + 1])));
        if constexpr (Columns > 5)
          dot5 = _mm512_dpwssd_epi32(
              dot5, a, _mm512_set1_epi32(pair(w5[2 * k], w5[2 * k + 1])));
        if constexpr (Columns > 6)
          dot6 = _mm512_dpwssd_epi32(
              dot6, a, _mm512_set1_epi32(pair(w6[2 * k], w6[2 * k + 1])));
        if constexpr (Columns > 7)
          dot7 = _mm512_dpwssd_epi32(
              dot7, a, _mm512_set1_epi32(pair(w7[2 * k], w7[2 * k + 1])));
        if constexpr (Columns > 8)
          dot8 = _mm512_dpwssd_epi32(
              dot8, a, _mm512_set1_epi32(pair(w8[2 * k], w8[2 * k + 1])));
        if constexpr (Columns > 9)
          dot9 = _mm512_dpwssd_epi32(
              dot9, a, _mm512_set1_epi32(pair(w9[2 * k], w9[2 * k + 1])));
        if constexpr (Columns > 10)
          dot10 = _mm512_dpwssd_epi32(
              dot10, a, _mm512_set1_epi32(pair(w10[2 * k], w10[2 * k + 1])));
        if constexpr (Columns > 11)
          dot11 = _mm512_dpwssd_epi32(
              dot11, a, _mm512_set1_epi32(pair(w11[2 * k], w11[2 * k + 1])));
      }
      const auto scales = _mm512_setr_ps(
          a0.scale, a1.scale, a2.scale, a3.scale,
          a4.scale, a5.scale, a6.scale, a7.scale, 0, 0, 0, 0, 0, 0, 0, 0);
      if constexpr (Columns > 0)
        sum0 = _mm512_add_ps(sum0, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot0), scales),
            _mm512_set1_ps(scale0)));
      if constexpr (Columns > 1)
        sum1 = _mm512_add_ps(sum1, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot1), scales),
            _mm512_set1_ps(scale1)));
      if constexpr (Columns > 2)
        sum2 = _mm512_add_ps(sum2, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot2), scales),
            _mm512_set1_ps(scale2)));
      if constexpr (Columns > 3)
        sum3 = _mm512_add_ps(sum3, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot3), scales),
            _mm512_set1_ps(scale3)));
      if constexpr (Columns > 4)
        sum4 = _mm512_add_ps(sum4, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot4), scales),
            _mm512_set1_ps(scale4)));
      if constexpr (Columns > 5)
        sum5 = _mm512_add_ps(sum5, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot5), scales),
            _mm512_set1_ps(scale5)));
      if constexpr (Columns > 6)
        sum6 = _mm512_add_ps(sum6, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot6), scales),
            _mm512_set1_ps(scale6)));
      if constexpr (Columns > 7)
        sum7 = _mm512_add_ps(sum7, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot7), scales),
            _mm512_set1_ps(scale7)));
      if constexpr (Columns > 8)
        sum8 = _mm512_add_ps(sum8, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot8), scales),
            _mm512_set1_ps(scale8)));
      if constexpr (Columns > 9)
        sum9 = _mm512_add_ps(sum9, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot9), scales),
            _mm512_set1_ps(scale9)));
      if constexpr (Columns > 10)
        sum10 = _mm512_add_ps(sum10, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot10), scales),
            _mm512_set1_ps(scale10)));
      if constexpr (Columns > 11)
        sum11 = _mm512_add_ps(sum11, _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot11), scales),
            _mm512_set1_ps(scale11)));
    }
    if constexpr (Columns > 0)
      store_m8_column(sum0, bias ? bias[n + 0] : 0.0F,
                      request.output + n + 0, request.output_row_stride);
    if constexpr (Columns > 1)
      store_m8_column(sum1, bias ? bias[n + 1] : 0.0F,
                      request.output + n + 1, request.output_row_stride);
    if constexpr (Columns > 2)
      store_m8_column(sum2, bias ? bias[n + 2] : 0.0F,
                      request.output + n + 2, request.output_row_stride);
    if constexpr (Columns > 3)
      store_m8_column(sum3, bias ? bias[n + 3] : 0.0F,
                      request.output + n + 3, request.output_row_stride);
    if constexpr (Columns > 4)
      store_m8_column(sum4, bias ? bias[n + 4] : 0.0F,
                      request.output + n + 4, request.output_row_stride);
    if constexpr (Columns > 5)
      store_m8_column(sum5, bias ? bias[n + 5] : 0.0F,
                      request.output + n + 5, request.output_row_stride);
    if constexpr (Columns > 6)
      store_m8_column(sum6, bias ? bias[n + 6] : 0.0F,
                      request.output + n + 6, request.output_row_stride);
    if constexpr (Columns > 7)
      store_m8_column(sum7, bias ? bias[n + 7] : 0.0F,
                      request.output + n + 7, request.output_row_stride);
    if constexpr (Columns > 8)
      store_m8_column(sum8, bias ? bias[n + 8] : 0.0F,
                      request.output + n + 8, request.output_row_stride);
    if constexpr (Columns > 9)
      store_m8_column(sum9, bias ? bias[n + 9] : 0.0F,
                      request.output + n + 9, request.output_row_stride);
    if constexpr (Columns > 10)
      store_m8_column(sum10, bias ? bias[n + 10] : 0.0F,
                      request.output + n + 10, request.output_row_stride);
    if constexpr (Columns > 11)
      store_m8_column(sum11, bias ? bias[n + 11] : 0.0F,
                      request.output + n + 11, request.output_row_stride);
  }
}

struct Block32WeightCodes {
  float scale = 0.0F;
  float second_scale = 0.0F;
  float minimum = 0.0F;
  std::array<std::int16_t, 32> values{};
};

template <PackedGgufWeightFormat Format>
Block32WeightCodes decode_block32_weight(const std::uint8_t *block,
                                         std::size_t subblock) noexcept {
  Block32WeightCodes result;
  if constexpr (Format == PackedGgufWeightFormat::Q4_0)
    result.scale = decode_direct_packed_cpu_q4_0_codes(
        std::span<const std::uint8_t, 18>(block, 18), result.values);
  else if constexpr (Format == PackedGgufWeightFormat::Q8_0)
    result.scale = decode_direct_packed_cpu_q8_0_codes(
        std::span<const std::uint8_t, 34>(block, 34), result.values);
  else if constexpr (Format == PackedGgufWeightFormat::Q5_0)
    result.scale = decode_direct_packed_cpu_q5_0_codes(
        std::span<const std::uint8_t, 22>(block, 22), result.values);
  else if constexpr (Format == PackedGgufWeightFormat::Q5_1) {
    const auto [scale, minimum] = decode_direct_packed_cpu_q5_1_codes(
        std::span<const std::uint8_t, 24>(block, 24), result.values);
    result.scale = scale;
    result.minimum = minimum;
  } else if constexpr (Format == PackedGgufWeightFormat::Q3_K) {
    const auto [first, second] = decode_direct_packed_cpu_q3_k_subblock(
        std::span<const std::uint8_t, 110>(block, 110), subblock,
        result.values);
    result.scale = first;
    result.second_scale = second;
  } else if constexpr (Format == PackedGgufWeightFormat::Q6_K) {
    const auto [first, second] = decode_direct_packed_cpu_q6_k_subblock(
        std::span<const std::uint8_t, 210>(block, 210), subblock,
        result.values);
    result.scale = first;
    result.second_scale = second;
  } else if constexpr (Format == PackedGgufWeightFormat::Q4_K) {
    const auto [scale, minimum] = decode_direct_packed_cpu_q4_k_subblock(
        std::span<const std::uint8_t, 144>(block, 144), subblock,
        result.values);
    result.scale = scale;
    result.minimum = -minimum;
  } else if constexpr (Format == PackedGgufWeightFormat::Q5_K) {
    const auto [scale, minimum] = decode_direct_packed_cpu_q5_k_subblock(
        std::span<const std::uint8_t, 176>(block, 176), subblock,
        result.values);
    result.scale = scale;
    result.minimum = -minimum;
  } else if constexpr (Format == PackedGgufWeightFormat::IQ4_NL) {
    result.scale = decode_direct_packed_cpu_iq4_nl_codes(
        std::span<const std::uint8_t, 18>(block, 18), result.values);
  } else if constexpr (Format == PackedGgufWeightFormat::IQ4_XS) {
    const auto [delta, scale] = decode_direct_packed_cpu_iq4_xs_subblock(
        std::span<const std::uint8_t, 136>(block, 136), subblock,
        result.values);
    result.scale = delta * static_cast<float>(scale);
  }
  if constexpr (Format != PackedGgufWeightFormat::Q3_K &&
                Format != PackedGgufWeightFormat::Q6_K)
    result.second_scale = result.scale;
  return result;
}

// A vector contains 16 INT32 lanes. Small row tiles use the other lanes for
// independent output columns: lane = column_in_vector * Rows + row. All forms
// retain one INT32 dot per 32-value block (two 16-value dots for signed K).
template <std::size_t Rows>
__attribute__((target("avx512f,avx512bw,avx512vnni"), always_inline)) inline __m512i
broadcast_rows(const void *values) {
  if constexpr (Rows == 2) {
    std::int64_t bits;
    std::memcpy(&bits, values, sizeof(bits));
    return _mm512_set1_epi64(bits);
  } else if constexpr (Rows == 4)
    return _mm512_broadcast_i32x4(
        _mm_loadu_si128(static_cast<const __m128i *>(values)));
  else if constexpr (Rows == 8)
    return _mm512_broadcast_i64x4(
        _mm256_loadu_si256(static_cast<const __m256i *>(values)));
  else
    return _mm512_loadu_si512(values);
}

template <std::size_t Rows, class Value>
__attribute__((target("avx512f,avx512bw,avx512vnni"), always_inline)) inline __m512i
broadcast_columns(const Value *values, std::size_t vector) {
  static_assert(sizeof(Value) == sizeof(std::int32_t));
  if constexpr (Rows == 16)
    return _mm512_set1_epi32(std::bit_cast<std::int32_t>(values[vector]));
  else {
    static constexpr auto lanes = [] {
      std::array<std::int32_t, 16> result{};
      for (std::size_t lane = 0; lane < result.size(); ++lane)
        result[lane] = lane / Rows;
      return result;
    }();
    const auto indices = _mm512_add_epi32(
        _mm512_loadu_si512(lanes.data()),
        _mm512_set1_epi32(static_cast<int>(vector * (16 / Rows))));
    return _mm512_permutexvar_epi32(
        indices, _mm512_maskz_loadu_epi32(0xff, values));
  }
}

template <std::size_t Rows, bool FullColumns, bool SignedK, bool Affine,
          bool AffineUsesFloatInput, class Decode>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void
block32_kernel_rows(std::size_t blocks, Decode decode,
                    const PreparedGemmNRangeExecutionRequest &request,
                    const float *bias) {
  static_assert(Rows == 2 || Rows == 4 || Rows == 8 || Rows == 16);
  constexpr std::size_t n_tile = 8, columns = 16 / Rows;
  constexpr std::size_t vectors = n_tile / columns;
  const auto input = request.converted_input;
  for (std::size_t row = 0; row < request.row_count; row += Rows) {
    const auto live_rows = std::min(Rows, request.row_count - row);
    for (auto first_n = request.n_begin; first_n < request.n_end;
         first_n += n_tile) {
      const auto live_n = FullColumns ? n_tile
                                     : std::min(n_tile, request.n_end - first_n);
      const auto live_vectors = (live_n + columns - 1) / columns;
      __m512 sums[vectors];
      for (std::size_t v = 0; v < live_vectors; ++v)
        sums[v] = _mm512_setzero_ps();
      for (std::size_t block = 0; block < blocks; ++block) {
        std::array<float, Rows> input_scales{}, input_sums{};
        std::array<std::array<std::int32_t, Rows>, 16> input_pairs{};
        for (std::size_t m = 0; m < live_rows; ++m) {
          const auto &a = input[(row + m) * blocks + block];
          input_scales[m] = a.scale;
          for (std::size_t k = 0; k < 16; ++k)
            input_pairs[k][m] = pair(a.values[2 * k], a.values[2 * k + 1]);
          if constexpr (Affine) {
            if constexpr (AffineUsesFloatInput) {
              input_sums[m] = a.original_sum;
            } else {
              std::int32_t code_sum = 0;
              for (const auto value : a.values)
                code_sum += value;
              input_sums[m] = static_cast<float>(code_sum) * a.scale;
            }
          }
        }
        // M16 broadcasts one column per vector: keep each decoded column
        // contiguous, as in the original kernel. Smaller tiles transpose for
        // a single vector load shared by several independent columns.
        std::array<std::array<std::int32_t, Rows == 16 ? 16 : n_tile>,
                   Rows == 16 ? n_tile : 16> weight_pairs;
        if constexpr (Rows != 16)
          for (auto &pairs : weight_pairs)
            pairs.fill(0);
        std::array<float, n_tile> weight_scales{}, second_scales{}, minima{};
        for (std::size_t n = 0; n < live_n; ++n) {
          const auto w = decode(first_n + n, block);
          weight_scales[n] = w.scale;
          second_scales[n] = w.second_scale;
          minima[n] = w.minimum;
          if constexpr (Rows == 16)
            // VNNI is x86-only: adjacent INT16 words already have the exact
            // little-endian pair representation consumed by VPDPWSSD.
            std::memcpy(weight_pairs[n].data(), w.values.data(),
                        sizeof(w.values));
          else
            for (std::size_t k = 0; k < 16; ++k)
              weight_pairs[k][n] = pair(w.values[2 * k], w.values[2 * k + 1]);
        }
        __m512i dots[vectors], second_dots[vectors];
        __m512i odd_dots[vectors], odd_second_dots[vectors];
        for (std::size_t v = 0; v < live_vectors; ++v) {
          dots[v] = _mm512_setzero_si512();
          if constexpr (Rows == 2)
            odd_dots[v] = _mm512_setzero_si512();
          if constexpr (SignedK) {
            second_dots[v] = _mm512_setzero_si512();
            if constexpr (Rows == 2)
              odd_second_dots[v] = _mm512_setzero_si512();
          }
        }
#pragma GCC unroll 16
        for (std::size_t k = 0; k < 16; ++k) {
          const auto a = broadcast_rows<Rows>(input_pairs[k].data());
#pragma GCC unroll 8
          for (std::size_t v = 0; v < vectors; ++v) {
            if (v >= live_vectors)
              break;
            __m512i w;
            if constexpr (Rows == 16)
              w = _mm512_set1_epi32(weight_pairs[v][k]);
            else
              w = broadcast_columns<Rows>(weight_pairs[k].data(), v);
            if constexpr (SignedK) {
              auto &destination = k < 8
                  ? (Rows == 2 && (k & 1) ? odd_dots[v] : dots[v])
                  : (Rows == 2 && (k & 1) ? odd_second_dots[v]
                                          : second_dots[v]);
              destination = _mm512_dpwssd_epi32(destination, a, w);
            } else {
              auto &destination = Rows == 2 && (k & 1) ? odd_dots[v] : dots[v];
              destination = _mm512_dpwssd_epi32(destination, a, w);
            }
          }
        }
        // M2 has only one column vector. Two independent integer chains hide
        // dot latency; their exact bounded sum precedes the unchanged FP32
        // block/half scaling. Other row tiles already have independent vectors.
        if constexpr (Rows == 2)
          for (std::size_t v = 0; v < live_vectors; ++v) {
            dots[v] = _mm512_add_epi32(dots[v], odd_dots[v]);
            if constexpr (SignedK)
              second_dots[v] = _mm512_add_epi32(
                  second_dots[v], odd_second_dots[v]);
          }
        const auto scales = _mm512_castsi512_ps(
            broadcast_rows<Rows>(input_scales.data()));
        const auto code_sums = _mm512_castsi512_ps(
            broadcast_rows<Rows>(input_sums.data()));
        for (std::size_t v = 0; v < live_vectors; ++v) {
          const auto weight_scale = _mm512_castsi512_ps(
              broadcast_columns<Rows>(weight_scales.data(), v));
          sums[v] = _mm512_add_ps(
              sums[v], _mm512_mul_ps(
                           _mm512_mul_ps(_mm512_cvtepi32_ps(dots[v]), scales),
                           weight_scale));
          if constexpr (SignedK) {
            const auto second_scale = _mm512_castsi512_ps(
                broadcast_columns<Rows>(second_scales.data(), v));
            sums[v] = _mm512_add_ps(
                sums[v], _mm512_mul_ps(
                             _mm512_mul_ps(_mm512_cvtepi32_ps(second_dots[v]),
                                           scales), second_scale));
          }
          if constexpr (Affine)
            sums[v] = _mm512_add_ps(
                sums[v], _mm512_mul_ps(
                             code_sums, _mm512_castsi512_ps(
                                 broadcast_columns<Rows>(minima.data(), v))));
        }
      }
      for (std::size_t v = 0; v < live_vectors; ++v) {
        std::array<float, 16> values;
        _mm512_storeu_ps(values.data(), sums[v]);
        for (std::size_t c = 0; c < columns && v * columns + c < live_n; ++c) {
          const auto n = first_n + v * columns + c;
          for (std::size_t m = 0; m < live_rows; ++m)
            request.output[(row + m) * request.output_row_stride + n] =
                values[c * Rows + m] + (bias ? bias[n] : 0.0F);
        }
      }
    }
  }
}

// Decide column tails once, before all block-dot loops. The N8 interior
// gets a constant vector count and no live-column branch in each K pair.
template <std::size_t Rows, bool SignedK, bool Affine,
          bool AffineUsesFloatInput, class Decode>
void block32_dispatch_rows(std::size_t blocks,
                           Decode decode,
                           const PreparedGemmNRangeExecutionRequest &request,
                           const float *bias) {
  const auto full_end = request.n_end -
                        (request.n_end - request.n_begin) % 8;
  if (full_end != request.n_begin) {
    auto full = request;
    full.n_end = full_end;
    block32_kernel_rows<Rows, true, SignedK, Affine, AffineUsesFloatInput>(
        blocks, decode, full, bias);
  }
  if (full_end != request.n_end) {
    auto tail = request;
    tail.n_begin = full_end;
    block32_kernel_rows<Rows, false, SignedK, Affine, AffineUsesFloatInput>(
        blocks, decode, tail, bias);
  }
}

// Every packed format and MXFP4 uses the same converted-input dot and output
// owner. Source decoders provide one transient block of integer codes and
// Float32 scales; only the source-specific extraction differs.
template <bool SignedK, bool Affine, bool AffineUsesFloatInput, class Decode>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void
block32_kernel_source(std::size_t blocks,
                      Decode decode,
                      const PreparedGemmNRangeExecutionRequest &request,
                      const float *bias, std::size_t row_tile = 0) {
  const auto input = request.converted_input;
  if (request.row_count == 1) {
    for (auto n = request.n_begin; n < request.n_end; ++n) {
      float sum = 0.0F;
      for (std::size_t block = 0; block < blocks; ++block) {
        const auto w = decode(n, block);
        const auto &a = input[block];
        if constexpr (SignedK) {
          for (std::size_t half = 0; half < 2; ++half) {
            const auto dot = _mm512_dpwssd_epi32(
                _mm512_setzero_si512(),
                _mm512_maskz_loadu_epi16(0xffffU,
                                         a.values.data() + half * 16),
                _mm512_maskz_loadu_epi16(0xffffU,
                                         w.values.data() + half * 16));
            sum += (static_cast<float>(_mm512_reduce_add_epi32(dot)) *
                    a.scale) * (half == 0 ? w.scale : w.second_scale);
          }
        } else {
          const auto dot = _mm512_dpwssd_epi32(
              _mm512_setzero_si512(), _mm512_loadu_si512(a.values.data()),
              _mm512_loadu_si512(w.values.data()));
          sum += (static_cast<float>(_mm512_reduce_add_epi32(dot)) * a.scale) *
                 w.scale;
        }
        if constexpr (Affine) {
          if constexpr (AffineUsesFloatInput)
            sum += a.original_sum * w.minimum;
          else {
            std::int32_t code_sum = 0;
            for (const auto value : a.values)
              code_sum += value;
            sum += (static_cast<float>(code_sum) * a.scale) * w.minimum;
          }
        }
      }
      request.output[n] = sum + (bias ? bias[n] : 0.0F);
    }
    return;
  }
  const auto rows = row_tile ? row_tile
                    : request.row_count <= 2 ? 2
                    : request.row_count <= 4 ? 4
                    : request.row_count <= 8 ? 8 : 16;
  switch (rows) {
  case 2:
    block32_dispatch_rows<2, SignedK, Affine, AffineUsesFloatInput>(
        blocks, decode, request, bias);
    break;
  case 4:
    block32_dispatch_rows<4, SignedK, Affine, AffineUsesFloatInput>(
        blocks, decode, request, bias);
    break;
  case 8:
    block32_dispatch_rows<8, SignedK, Affine, AffineUsesFloatInput>(
        blocks, decode, request, bias);
    break;
  case 16:
    block32_dispatch_rows<16, SignedK, Affine, AffineUsesFloatInput>(
        blocks, decode, request, bias);
    break;
  default:
    throw std::invalid_argument("CPU VNNI row tile must be 2, 4, 8 or 16");
  }
}

// Q5_0 keeps its tuned M8 interior; all remaining packed formats use the
// common physical row/N-job calculation above.
template <PackedGgufWeightFormat Format>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void
block32_kernel(const PackedGgufWeightBinding &weight,
               const PreparedGemmNRangeExecutionRequest &request,
               const float *bias, std::size_t row_tile = 0) {
  static_assert(Format == PackedGgufWeightFormat::Q4_0 ||
                Format == PackedGgufWeightFormat::Q8_0 ||
                Format == PackedGgufWeightFormat::Q5_0 ||
                Format == PackedGgufWeightFormat::Q5_1 ||
                Format == PackedGgufWeightFormat::Q3_K ||
                Format == PackedGgufWeightFormat::Q6_K ||
                Format == PackedGgufWeightFormat::Q4_K ||
                Format == PackedGgufWeightFormat::Q5_K ||
                Format == PackedGgufWeightFormat::IQ4_NL ||
                Format == PackedGgufWeightFormat::IQ4_XS);
  constexpr bool signed_k = Format == PackedGgufWeightFormat::Q3_K ||
                            Format == PackedGgufWeightFormat::Q6_K;
  constexpr bool k_format = signed_k ||
                            Format == PackedGgufWeightFormat::Q4_K ||
                            Format == PackedGgufWeightFormat::Q5_K ||
                            Format == PackedGgufWeightFormat::IQ4_XS;
  constexpr bool affine = Format == PackedGgufWeightFormat::Q5_1 ||
                          Format == PackedGgufWeightFormat::Q4_K ||
                          Format == PackedGgufWeightFormat::Q5_K;
  constexpr std::size_t block_bytes =
      Format == PackedGgufWeightFormat::Q4_0 ? 18 :
      Format == PackedGgufWeightFormat::Q8_0 ? 34 :
      Format == PackedGgufWeightFormat::Q5_0 ? 22 :
      Format == PackedGgufWeightFormat::Q5_1 ? 24 :
      Format == PackedGgufWeightFormat::Q3_K ? 110 :
      Format == PackedGgufWeightFormat::Q6_K ? 210 :
      Format == PackedGgufWeightFormat::Q4_K ? 144 :
      Format == PackedGgufWeightFormat::Q5_K ? 176 :
      Format == PackedGgufWeightFormat::IQ4_NL ? 18 : 136;
  const auto blocks = k_format ? (weight.logical_k() + 31) / 32
                               : weight.blocks_per_row();
  const auto decode = [&](std::size_t n, std::size_t block) {
    return decode_block32_weight<Format>(
        weight.payload_data() + n * weight.physical_row_bytes() +
            (k_format ? block / 8 : block) * block_bytes,
        k_format ? block % 8 : 0);
  };
  block32_kernel_source<signed_k, affine, k_format>(
      blocks, decode, request, bias, row_tile);
}

void mxfp4_block32_kernel(
    const Mxfp4WeightBinding &weight,
    const PreparedGemmNRangeExecutionRequest &request, const float *bias) {
  const auto blocks = weight.blocks_per_row();
  const auto *codes = weight.expert_blocks_data();
  const auto *scales = weight.expert_scales_data();
  const auto decode = [&](std::size_t n, std::size_t block) {
    Block32WeightCodes result;
    const auto scale = scales[n * blocks + block];
    if (scale == 0xffU)
      std::abort();
    result.scale = std::ldexp(1.0F, static_cast<int>(scale) - 128);
    result.second_scale = result.scale;
    const auto *packed = codes + (n * blocks + block) * 16;
    for (std::size_t lane = 0; lane < 32; ++lane) {
      const auto byte = packed[lane / 2];
      const auto code = static_cast<std::uint8_t>(
          lane % 2 == 0 ? byte & 15U : byte >> 4U);
      result.values[lane] = mxfp4::decode_e2m1_half_units(code);
    }
    return result;
  };
  block32_kernel_source<false, false, false>(
      blocks, decode, request, bias);
}
#endif
} // namespace

void execute_cpu_block32_vnni(const PackedGgufWeightBinding &weight,
                              const PreparedGemmNRangeExecutionRequest &request,
                              const float *bias, std::size_t m8_n_tile,
                              std::size_t row_tile) {
#ifdef VULFORMER_CPU_BLOCK32_VNNI
  if (cpu_vnni_capabilities().supports_block32_int16()) {
    switch (weight.format()) {
    case PackedGgufWeightFormat::Q5_0:
      if (request.row_count == 8 && row_tile == 0) {
        const auto full_n_end = request.n_end -
            (request.n_end - request.n_begin) % m8_n_tile;
        switch (m8_n_tile) {
        case 1: q5_0_m8<1>(weight, request, bias, full_n_end); break;
        case 2: q5_0_m8<2>(weight, request, bias, full_n_end); break;
        case 3: q5_0_m8<3>(weight, request, bias, full_n_end); break;
        case 4: q5_0_m8<4>(weight, request, bias, full_n_end); break;
        case 5: q5_0_m8<5>(weight, request, bias, full_n_end); break;
        case 6: q5_0_m8<6>(weight, request, bias, full_n_end); break;
        case 7: q5_0_m8<7>(weight, request, bias, full_n_end); break;
        case 8: q5_0_m8<8>(weight, request, bias, full_n_end); break;
        case 9: q5_0_m8<9>(weight, request, bias, full_n_end); break;
        case 10: q5_0_m8<10>(weight, request, bias, full_n_end); break;
        case 11: q5_0_m8<11>(weight, request, bias, full_n_end); break;
        case 12: q5_0_m8<12>(weight, request, bias, full_n_end); break;
        default: throw std::invalid_argument("CPU Q5_0 M8 N tile must be 1..12");
        }
        if (full_n_end != request.n_end) {
          auto tail = request;
          tail.n_begin = full_n_end;
          block32_kernel<PackedGgufWeightFormat::Q5_0>(weight, tail, bias);
        }
      } else
        block32_kernel<PackedGgufWeightFormat::Q5_0>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q4_0:
      block32_kernel<PackedGgufWeightFormat::Q4_0>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q8_0:
      block32_kernel<PackedGgufWeightFormat::Q8_0>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q5_1:
      block32_kernel<PackedGgufWeightFormat::Q5_1>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q3_K:
      block32_kernel<PackedGgufWeightFormat::Q3_K>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q6_K:
      block32_kernel<PackedGgufWeightFormat::Q6_K>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q4_K:
      block32_kernel<PackedGgufWeightFormat::Q4_K>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::Q5_K:
      block32_kernel<PackedGgufWeightFormat::Q5_K>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::IQ4_NL:
      block32_kernel<PackedGgufWeightFormat::IQ4_NL>(weight, request, bias, row_tile);
      return;
    case PackedGgufWeightFormat::IQ4_XS:
      block32_kernel<PackedGgufWeightFormat::IQ4_XS>(weight, request, bias, row_tile);
      return;
    default: break;
    }
  }
#endif
  throw std::runtime_error("CPU block-32 INT16 VNNI format or ISA is unavailable");
}

void execute_cpu_mxfp4_block32_vnni(
    const Mxfp4WeightBinding &weight,
    const PreparedGemmNRangeExecutionRequest &request, const float *bias) {
#ifdef VULFORMER_CPU_BLOCK32_VNNI
  if (cpu_vnni_capabilities().supports_block32_int16() && weight.is_valid()) {
    mxfp4_block32_kernel(weight, request, bias);
    return;
  }
#endif
  throw std::runtime_error("CPU MXFP4 INT16 VNNI source or ISA is unavailable");
}
} // namespace vulformer
