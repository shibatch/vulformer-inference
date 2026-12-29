#ifndef VULFORMER_Q5_0_PROJECTION_ACCESS
#define VULFORMER_Q5_0_PROJECTION_ACCESS

#include "projection_weight_bias_access.glsl"

// Reconstruct the native BF16 storage bits before the common arithmetic
// helper widens them. Casting the decoded Float32 value to uint16_t would
// instead turn its numeric magnitude into an unrelated BF16 bit pattern.
VULFORMER_INPUT_SCALAR vulformer_q5_0_input_raw(uint index) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#if VULFORMER_INPUT_STORAGE == 2
    return uint16_t(vulformer_bfloat16_rne_bits(load_input_activation(index)));
#else
    return VULFORMER_INPUT_SCALAR(load_input_activation(index));
#endif
#else
    return input_buffer.values[index];
#endif
}

void vulformer_q5_0_store_output(uint index, float value) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    store_output_activation(index, value);
#else
    output_buffer.values[index] = vulformer_store_activation(value);
#endif
}

#endif
