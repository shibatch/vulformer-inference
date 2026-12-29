#include "kv/kv_block_codec.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"
#include "core/cpu_isa_capabilities.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#if (defined(__i386__) || defined(__x86_64__)) &&                              \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VULFORMER_KV_AVX512 1
#endif

namespace vulformer {
namespace {

constexpr int kQ4MaximumCode = 15;
constexpr std::size_t kQ4HeaderBytes = 2 * sizeof(std::uint16_t);
constexpr std::size_t kQ4GroupBytes = kQ4HeaderBytes + kKvQ4GroupChannels / 2;
constexpr std::size_t kQ4PayloadBytes = 2 * kQ4GroupBytes;

int maximum_code(KvBlockFormat format) {
  switch (format) {
  case KvBlockFormat::Q8_32_F32:
    return 127;
  case KvBlockFormat::Q10_32_F32:
    return 511;
  case KvBlockFormat::Q4_16_F16:
    return kQ4MaximumCode;
  }
  throw std::invalid_argument("unknown KV block format");
}

// The ten-bit stream uses little-endian bit positions, including fields that
// cross bytes. No group crosses a token/head/K-or-V boundary.
void store_ten_bit_code(std::span<std::uint8_t> bytes, std::size_t lane,
                        int code) noexcept {
  const auto field = static_cast<unsigned>(code) & 0x3ffU;
  for (unsigned bit = 0; bit < 10; ++bit) {
    const auto position = lane * 10 + bit;
    bytes[position / 8] |=
        static_cast<std::uint8_t>(((field >> bit) & 1U) << (position % 8));
  }
}

int load_ten_bit_code(std::span<const std::uint8_t> bytes,
                      std::size_t lane) noexcept {
  // Ten-bit fields start at shifts 0/2/4/6, so exactly two bytes cover
  // every lane, including the last lane at payload bytes 38/39. Extract the
  // field directly without changing the signed-code or stream contract.
  const auto position = lane * 10;
  const auto offset = position / 8;
  const auto shift = position % 8;
  const unsigned field =
      ((static_cast<unsigned>(bytes[offset]) >> shift) |
       (static_cast<unsigned>(bytes[offset + 1]) << (8 - shift))) &
      0x3ffU;
  return (field & 0x200U) != 0 ? static_cast<int>(field) - 1024
                               : static_cast<int>(field);
}

// Both operands are binary32 and the useful rounded result has at most ten
// bits. Binary64 division has more than enough precision to distinguish an
// attainable half-integer quotient from its nearest non-tie neighbor; the
// explicit round below supplies the format's ties-away rule.
int quantize_channel(float value, float scale, int limit) noexcept {
  const double magnitude =
      std::abs(static_cast<double>(value) / static_cast<double>(scale));
  const int code =
      magnitude >= limit ? limit : static_cast<int>(std::round(magnitude));
  return value < 0.0f ? -code : code;
}

// Differences are rounded to a binary32 significand. Extending the exponent
// by one bit of range avoids overflow for a block spanning both finite limits.
double affine_delta(float high, float low) noexcept {
  const double delta = static_cast<double>(high) - low;
  if (delta > std::numeric_limits<float>::max())
    return static_cast<double>(static_cast<float>(delta * 0.5)) * 2.0;
  return static_cast<float>(delta);
}

float block_scale(double range, int limit) noexcept {
  if (range == 0.0)
    return 0.0f;
  return std::max(static_cast<float>(range / limit),
                  std::numeric_limits<float>::denorm_min());
}

void store_float(std::span<std::uint8_t> encoded, float value) noexcept {
  bytes::store_little_u32(std::bit_cast<std::uint32_t>(value), encoded.first<4>());
}

float load_float(std::span<const std::uint8_t> encoded) noexcept {
  return std::bit_cast<float>(bytes::load_little_u32(encoded.first<4>()));
}

void encode_q4_group(std::span<const float> channels,
                     std::span<std::uint8_t> encoded) {
  float minimum = channels.front();
  float maximum = minimum;
  for (float value : channels) {
    if (!std::isfinite(value))
      throw std::invalid_argument("nonfinite KV block candidate");
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  const float scale = block_scale(affine_delta(maximum, minimum), kQ4MaximumCode);
  const auto stored_scale = bytes::binary16_saturated_rne(scale);
  auto stored_minimum = bytes::binary16_saturated_rne(minimum);
  if (stored_minimum == 0x8000U)
    stored_minimum = 0;
  bytes::store_little_u32(stored_scale | (std::uint32_t{stored_minimum} << 16),
                          encoded.first<kQ4HeaderBytes>());
  // Calculate codes with the original FP32 parameters. A scale that rounds
  // to zero is stored as a constant group with zero codes.
  if (stored_scale == 0)
    return;
  for (std::size_t lane = 0; lane < channels.size(); ++lane) {
    const auto code = static_cast<unsigned>(std::min(
        std::round(affine_delta(channels[lane], minimum) / scale),
        static_cast<double>(kQ4MaximumCode)));
    encoded[kQ4HeaderBytes + lane / 2] |=
        static_cast<std::uint8_t>(code << (4 * (lane % 2)));
  }
}

float decode_channel(KvBlockGroupParameters params, int code) noexcept {
  const double value = static_cast<double>(params.scale) * code + params.minimum;
  const double maximum = std::numeric_limits<float>::max();
  return static_cast<float>(std::clamp(value, -maximum, maximum));
}

bool avx512_decode_available() noexcept {
#ifdef VULFORMER_KV_AVX512
  const auto host = CpuIsaCapabilities::execution();
  return host.avx512f() && host.avx512bw();
#else
  return false;
#endif
}

int load_code(KvBlockFormat format, std::span<const std::uint8_t> encoded,
              std::size_t lane) noexcept {
  if (format == KvBlockFormat::Q4_16_F16) {
    const auto group_begin = lane / kKvQ4GroupChannels * kQ4GroupBytes;
    const auto within_group = lane % kKvQ4GroupChannels;
    return (encoded[group_begin + kQ4HeaderBytes + within_group / 2] >>
            (4 * (within_group % 2))) & kQ4MaximumCode;
  }
  return format == KvBlockFormat::Q8_32_F32
      ? (encoded[4 + lane] < 128 ? static_cast<int>(encoded[4 + lane])
                                : static_cast<int>(encoded[4 + lane]) - 256)
      : load_ten_bit_code(encoded.subspan(4, 40), lane);
}

// Both physical decoders fill private scratch and summarize every code,
// including padding. The caller alone validates before publishing any output.
std::pair<std::uint32_t, bool>
decode_scalar(KvBlockFormat format, std::span<const std::uint8_t> encoded,
              const KvBlockParameters &params,
              std::span<float, 32> decoded) noexcept {
  std::uint32_t nonzero = 0;
  bool reserved = false;
  const int limit = maximum_code(format);
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const int code = load_code(format, encoded, lane);
    reserved |= code == -(limit + 1);
    nonzero |= static_cast<std::uint32_t>(code != 0) << lane;
    const auto group = format == KvBlockFormat::Q4_16_F16
        ? lane / kKvQ4GroupChannels : 0;
    decoded[lane] = decode_channel(params[group], code);
  }
  return {nonzero, reserved};
}

#ifdef VULFORMER_KV_AVX512
// Both floating and integer consumers share this exact code reader.
// Masked loads stop at the payload boundary; no padding is required.
__attribute__((target("avx512f,avx512bw"), always_inline)) inline void
unpack_codes_avx512(KvBlockFormat format,
                    std::span<const std::uint8_t> encoded, __m512i (&codes)[2]) noexcept {
  if (format == KvBlockFormat::Q8_32_F32) {
    codes[0] = _mm512_cvtepi8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(encoded.data() + 4)));
    codes[1] = _mm512_cvtepi8_epi32(_mm_loadu_si128(
        reinterpret_cast<const __m128i *>(encoded.data() + 20)));
  } else if (format == KvBlockFormat::Q4_16_F16) {
    const auto indices = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0,
                                          1, 1, 1, 1, 1, 1, 1, 1);
    const auto shifts = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28,
                                         0, 4, 8, 12, 16, 20, 24, 28);
    const auto mask = _mm512_set1_epi32(kQ4MaximumCode);
    for (int half = 0; half < 2; ++half) {
      const auto *group = encoded.data() + half * kQ4GroupBytes;
      const auto payload = _mm512_zextsi128_si512(_mm_loadl_epi64(
          reinterpret_cast<const __m128i *>(group + kQ4HeaderBytes)));
      codes[half] = _mm512_and_si512(
          _mm512_srlv_epi32(_mm512_permutexvar_epi32(indices, payload), shifts),
          mask);
    }
  } else {
    const auto payload = _mm512_maskz_loadu_epi32(0x03ff, encoded.data() + 4);
    const auto indices =
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4);
    const auto shifts = _mm512_setr_epi32(0, 10, 20, 30, 8, 18, 28, 6, 16, 26,
                                          4, 14, 24, 2, 12, 22);
    for (int half = 0; half < 2; ++half) {
      const auto at = _mm512_add_epi32(indices, _mm512_set1_epi32(half * 5));
      const auto low =
          _mm512_srlv_epi32(_mm512_permutexvar_epi32(at, payload), shifts);
      const auto high = _mm512_sllv_epi32(
          _mm512_permutexvar_epi32(_mm512_add_epi32(at, _mm512_set1_epi32(1)),
                                   payload),
          _mm512_sub_epi32(_mm512_set1_epi32(32), shifts));
      const auto field =
          _mm512_and_si512(_mm512_or_si512(low, high), _mm512_set1_epi32(1023));
      codes[half] = _mm512_srai_epi32(_mm512_slli_epi32(field, 22), 22);
    }
  }
}

// Binary64 multiply/clamp and ordinary narrowing preserve finite extremes
// and subnormal rounding of the scalar decoder.
__attribute__((target("avx512f,avx512bw"))) std::pair<std::uint32_t, bool>
decode_avx512(KvBlockFormat format, std::span<const std::uint8_t> encoded,
              const KvBlockParameters &params,
              std::span<float, 32> decoded) noexcept {
  __m512i codes[2];
  unpack_codes_avx512(format, encoded, codes);
  std::uint32_t nonzero = 0;
  bool reserved = false;
  const auto forbidden = _mm512_set1_epi32(-maximum_code(format) - 1);
  const auto maximum = _mm512_set1_pd(std::numeric_limits<float>::max());
  const auto minimum = _mm512_set1_pd(-std::numeric_limits<float>::max());
  for (int half = 0; half < 2; ++half) {
    const auto group = params[format == KvBlockFormat::Q4_16_F16 ? half : 0];
    const auto factor = _mm512_set1_pd(group.scale);
    const auto offset = _mm512_set1_pd(group.minimum);
    nonzero |= static_cast<std::uint32_t>(_mm512_cmpneq_epi32_mask(
                   codes[half], _mm512_setzero_si512()))
               << (half * 16);
    reserved |= _mm512_cmpeq_epi32_mask(codes[half], forbidden) != 0;
    for (int part = 0; part < 2; ++part) {
      const auto integers = part == 0
                                ? _mm512_castsi512_si256(codes[half])
                                : _mm512_extracti64x4_epi64(codes[half], 1);
      const auto product = _mm512_mul_pd(_mm512_cvtepi32_pd(integers), factor);
      const auto value = _mm512_add_pd(product, offset);
      const auto bounded =
          _mm512_min_pd(_mm512_max_pd(value, minimum), maximum);
      _mm256_storeu_ps(decoded.data() + half * 16 + part * 8,
                       _mm512_cvtpd_ps(bounded));
    }
  }
  return {nonzero, reserved};
}

__attribute__((target("avx512f,avx512bw"))) std::pair<std::uint32_t, bool>
decode_integer_avx512(KvBlockFormat format,
                     std::span<const std::uint8_t> encoded,
                     std::span<std::int16_t, 32> decoded) noexcept {
  __m512i codes[2];
  unpack_codes_avx512(format, encoded, codes);
  std::uint32_t nonzero = 0;
  bool reserved = false;
  const auto forbidden = _mm512_set1_epi32(-maximum_code(format) - 1);
  for (int half = 0; half < 2; ++half) {
    nonzero |= static_cast<std::uint32_t>(_mm512_cmpneq_epi32_mask(
        codes[half], _mm512_setzero_si512())) << (half * 16);
    reserved |= _mm512_cmpeq_epi32_mask(codes[half], forbidden) != 0;
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(decoded.data() + half * 16),
                       _mm512_cvtepi32_epi16(codes[half]));
  }
  return {nonzero, reserved};
}
#endif

KvBlockParameters validate_decode_input(KvBlockFormat format,
                                        std::span<const std::uint8_t> encoded,
                                        std::size_t channels) {
  if (!channels || channels > 32 || encoded.size() != kv_block_payload_bytes(format))
    throw std::invalid_argument("invalid KV block channel or input extent");
  KvBlockParameters params{};
  const bool affine = format == KvBlockFormat::Q4_16_F16;
  const auto group_count = affine ? params.size() : 1;
  for (std::size_t group = 0; group != group_count; ++group) {
    const auto source = encoded.subspan(group * kQ4GroupBytes);
    auto &entry = params[group];
    if (affine) {
      entry.scale = bytes::binary16(bytes::load_little_u16(source.first<2>()));
      entry.minimum = bytes::binary16(
          bytes::load_little_u16(source.subspan<2, 2>()));
    } else {
      entry.scale = load_float(source);
    }
    if (!std::isfinite(entry.scale) || std::signbit(entry.scale))
      throw std::invalid_argument("invalid KV block scale");
    if (affine) {
      if (!std::isfinite(entry.minimum) ||
          (entry.minimum == 0.0f && std::signbit(entry.minimum)))
        throw std::invalid_argument("invalid KV block minimum");
      if (group * kKvQ4GroupChannels >= channels &&
          (entry.scale != 0.0f || entry.minimum != 0.0f))
        throw std::invalid_argument("nonzero parameters in empty KV block group");
    }
  }
  return params;
}

void validate_decoded_codes(KvBlockFormat format, const KvBlockParameters &params,
                            std::uint32_t nonzero, bool reserved,
                            std::size_t channels) {
  if (reserved)
    throw std::invalid_argument("reserved KV block code");
  const auto logical_mask = channels == 32 ? UINT32_MAX
      : (std::uint32_t{1} << channels) - 1;
  if (nonzero & ~logical_mask)
    throw std::invalid_argument("nonzero KV block tail code");
  if (format == KvBlockFormat::Q4_16_F16) {
    constexpr auto group_mask = (1u << kKvQ4GroupChannels) - 1;
    for (const auto &group : params) {
      if ((group.scale == 0.0f) != ((nonzero & group_mask) == 0))
        throw std::invalid_argument("noncanonical KV block scale and codes");
      nonzero >>= kKvQ4GroupChannels;
    }
  } else if ((params[0].scale == 0.0f) != (nonzero == 0)) {
    throw std::invalid_argument("noncanonical KV block scale and codes");
  }
}

} // namespace

bool kv_block_decode_implementation_available(
    KvBlockDecodeImplementation implementation) noexcept {
  return implementation == KvBlockDecodeImplementation::Auto ||
         implementation == KvBlockDecodeImplementation::Scalar ||
         (implementation == KvBlockDecodeImplementation::Avx512 &&
          avx512_decode_available());
}

std::size_t kv_block_payload_bytes(KvBlockFormat format) {
  switch (format) {
  case KvBlockFormat::Q8_32_F32:
    return 36;
  case KvBlockFormat::Q10_32_F32:
    return 44;
  case KvBlockFormat::Q4_16_F16:
    return kQ4PayloadBytes;
  }
  throw std::invalid_argument("unknown KV block format");
}

void encode_kv_block(KvBlockFormat format, std::span<const float> channels,
                     std::span<std::uint8_t> output) {
  const auto payload_bytes = kv_block_payload_bytes(format);
  if (channels.empty() || channels.size() > 32 ||
      output.size() != payload_bytes)
    throw std::invalid_argument("invalid KV block channel or output extent");

  std::array<std::uint8_t, 44> prepared{};
  if (format == KvBlockFormat::Q4_16_F16) {
    for (std::size_t begin = 0; begin < channels.size(); begin += kKvQ4GroupChannels) {
      const auto count = std::min(kKvQ4GroupChannels, channels.size() - begin);
      encode_q4_group(channels.subspan(begin, count), std::span(prepared).subspan(
          begin / kKvQ4GroupChannels * kQ4GroupBytes, kQ4GroupBytes));
    }
    std::memcpy(output.data(), prepared.data(), payload_bytes);
    return;
  }

  float maximum = 0.0f;
  for (float value : channels) {
    if (!std::isfinite(value))
      throw std::invalid_argument("nonfinite KV block candidate");
    maximum = std::max(maximum, std::abs(value));
  }
  const int limit = maximum_code(format);
  const float scale = block_scale(maximum, limit);
  store_float(prepared, scale);
  for (std::size_t lane = 0; lane < channels.size(); ++lane) {
    const int code = scale == 0.0f ? 0 :
        quantize_channel(channels[lane], scale, limit);
    if (format == KvBlockFormat::Q8_32_F32) {
      prepared[4 + lane] = static_cast<std::uint8_t>(code);
    } else {
      store_ten_bit_code(std::span(prepared).subspan(4, 40), lane, code);
    }
  }
  std::memcpy(output.data(), prepared.data(), payload_bytes);
}

void decode_kv_block(KvBlockFormat format,
                     std::span<const std::uint8_t> encoded,
                     std::span<float> channels,
                     KvBlockDecodeImplementation implementation) {
  const auto params = validate_decode_input(format, encoded, channels.size());
  if (!kv_block_decode_implementation_available(implementation))
    throw std::invalid_argument("requested KV block decoder is unavailable");

  std::array<float, 32> decoded{};
  const auto [nonzero, reserved] = [&] {
#ifdef VULFORMER_KV_AVX512
    if (implementation != KvBlockDecodeImplementation::Scalar &&
        avx512_decode_available())
      return decode_avx512(format, encoded, params, decoded);
#endif
    return decode_scalar(format, encoded, params, decoded);
  }();
  validate_decoded_codes(format, params, nonzero, reserved, channels.size());
  std::copy_n(decoded.begin(), channels.size(), channels.begin());
}

KvBlockParameters decode_kv_block_codes(KvBlockFormat format,
                                      std::span<const std::uint8_t> encoded,
                                      std::span<std::int16_t> channels) {
  const auto params = validate_decode_input(format, encoded, channels.size());
  std::array<std::int16_t, 32> decoded;
  const auto [nonzero, reserved] = [&] {
#ifdef VULFORMER_KV_AVX512
    if (avx512_decode_available())
      return decode_integer_avx512(format, encoded, decoded);
#endif
    std::uint32_t nonzero = 0;
    bool reserved = false;
    for (std::size_t lane = 0; lane < 32; ++lane) {
      const auto code = load_code(format, encoded, lane);
      decoded[lane] = static_cast<std::int16_t>(code);
      reserved |= code == -maximum_code(format) - 1;
      nonzero |= static_cast<std::uint32_t>(code != 0) << lane;
    }
    return std::pair{nonzero, reserved};
  }();
  validate_decoded_codes(format, params, nonzero, reserved, channels.size());
  std::copy_n(decoded.begin(), channels.size(), channels.begin());
  return params;
}

} // namespace vulformer
