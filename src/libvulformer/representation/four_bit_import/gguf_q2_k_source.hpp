#pragma once

#include <cstdint>
#include <span>

namespace vulformer::four_bit_import {

void decode_gguf_q2_k_block(std::span<const std::uint8_t> encoded,
                            std::span<float> decoded);

} // namespace vulformer::four_bit_import
