#pragma once

#include <cstdint>
#include <span>

namespace vulformer::four_bit_import {

// Source-only block decoders for GGUF IQ3 types 18 and 21. The common
// four-bit importer owns allocation, executable layout and downstream GEMM.
void decode_gguf_iq3_xxs_block(std::span<const std::uint8_t> encoded,
                               std::span<float> decoded);
void decode_gguf_iq3_s_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded);

} // namespace vulformer::four_bit_import
