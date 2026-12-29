// GGUF Q3_K splits each signed six-bit scale across nibble and two-bit
// planes. These pure bit decoders are shared by gather and both GEMM inputs.
int vulformer_q3_scale(uint low_byte, uint high_byte, uint index) {
    const uint low = (low_byte >> (4u * (index >> 3u))) & 15u;
    const uint high = (high_byte >> (2u * (index >> 2u))) & 3u;
    return int(low | (high << 4u)) - 32;
}

int vulformer_q3_code(uint low_byte, uint sign_byte, uint segment) {
    const uint low = (low_byte >> (2u * (segment & 3u))) & 3u;
    return int(low) - ((sign_byte & (1u << segment)) != 0u ? 0 : 4);
}
