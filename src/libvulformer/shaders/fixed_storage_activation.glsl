#ifndef VULFORMER_FIXED_STORAGE_ACTIVATION
#define VULFORMER_FIXED_STORAGE_ACTIVATION

#include "fixed_storage_fp32.glsl"

float vulformer_fixed_load_activation(uvec2 address, uint index) {
#if VULFORMER_INPUT_STORAGE == 0
    return vulformer_fixed_load_f32(address, index);
#else
    uint bits = vulformer_fixed_load_u16(address, index);
#if VULFORMER_INPUT_STORAGE == 1
    return unpackHalf2x16(bits).x;
#else
    return uintBitsToFloat(bits << 16u);
#endif
#endif
}

float vulformer_fixed_load_output_activation(uvec2 address, uint index) {
#if VULFORMER_OUTPUT_STORAGE == 0
    return vulformer_fixed_load_f32(address, index);
#else
    uint bits = vulformer_fixed_load_u16(address, index);
#if VULFORMER_OUTPUT_STORAGE == 1
    return unpackHalf2x16(bits).x;
#else
    return uintBitsToFloat(bits << 16u);
#endif
#endif
}

void vulformer_fixed_store_activation(uvec2 address, uint index, float value) {
#if VULFORMER_OUTPUT_STORAGE == 0
    vulformer_fixed_store_f32(address, index, value);
#elif VULFORMER_OUTPUT_STORAGE == 1
    vulformer_fixed_store_u16(address, index,
                              vulformer_float16_saturated_rne_bits(value));
#else
    vulformer_fixed_store_u16(address, index,
                              vulformer_bfloat16_rne_bits(value));
#endif
}

#endif
