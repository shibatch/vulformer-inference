#ifndef VULFORMER_PROJECTION_WEIGHT_BIAS_ACCESS
#define VULFORMER_PROJECTION_WEIGHT_BIAS_ACCESS

#include "projection_weight_pointers.glsl"

uint vulformer_projection_weight_word(uint index) {
#ifdef VULFORMER_FIXED_GROUPED
    uvec2 address = vulformer_invocation_pointer(4u);
    return vulformer_fixed_load_u32(address, index);
#elif defined(VULFORMER_FIXED_STORAGE_PRIMARY)
    return vulformer_fixed_load_u32(projection_weight_pointer, index);
#else
    return weight_buffer.words[index];
#endif
}

float vulformer_projection_bias_value(uint index) {
#ifdef VULFORMER_FIXED_GROUPED
    return vulformer_fixed_load_f32(vulformer_invocation_pointer(6u), index);
#elif defined(VULFORMER_FIXED_STORAGE_PRIMARY)
    return vulformer_fixed_load_f32(projection_bias_pointer, index);
#else
    return bias_buffer.values[index];
#endif
}

#endif
