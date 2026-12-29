#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace vulformer {

// One encoded group belongs to one token, one physical KV head, and either K
// or V. Page owners compose groups; this codec owns only the canonical bytes.
enum class KvBlockFormat : std::uint8_t {
  Q8_32_F32 = 1,
  Q10_32_F32 = 2,
  Q4_16_F16 = 4,
};
inline constexpr std::size_t kKvQ4GroupChannels = 16;

// Physical implementations preserve the same bytes, validation and arithmetic.
// Explicit selection supports direct tests and offline measurement only;
// production callers normally leave Auto selected.
enum class KvBlockDecodeImplementation { Auto, Scalar, Avx512 };
bool kv_block_decode_implementation_available(
    KvBlockDecodeImplementation implementation) noexcept;

std::size_t kv_block_payload_bytes(KvBlockFormat format);

// Encode one to 32 logical channels into exactly one canonical block. All
// input validation completes before output changes, so callers can preflight
// an authorized candidate slot without partially publishing its bytes.
void encode_kv_block(KvBlockFormat format, std::span<const float> channels,
                     std::span<std::uint8_t> output);

// Validate the entire stored block, including reserved and padded codes,
// before exposing decoded logical channels to an attention consumer.
void decode_kv_block(KvBlockFormat format,
                     std::span<const std::uint8_t> encoded,
                     std::span<float> channels,
                     KvBlockDecodeImplementation implementation =
                         KvBlockDecodeImplementation::Auto);

struct KvBlockGroupParameters {
  float scale;
  float minimum;
};
using KvBlockParameters = std::array<KvBlockGroupParameters, 2>;

// The same validated bytes as decode_kv_block, exposed before applying scale
// and minimum for integer-dot consumers. Q4 has one parameter pair per
// 16 channels. Signed formats use only the first pair with zero minimum.
KvBlockParameters decode_kv_block_codes(KvBlockFormat format,
                                      std::span<const std::uint8_t> encoded,
                                      std::span<std::int16_t> channels);

} // namespace vulformer
