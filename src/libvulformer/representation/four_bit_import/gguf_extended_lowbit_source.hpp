#pragma once

#include <cstdint>
#include <span>

namespace vulformer::four_bit_import {

void decode_gguf_q1_0_block(std::span<const std::uint8_t> encoded,
                            std::span<float> decoded);
void decode_gguf_q2_0_block(std::span<const std::uint8_t> encoded,
                            std::span<float> decoded);
void decode_gguf_nvfp4_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded);

} // namespace vulformer::four_bit_import
