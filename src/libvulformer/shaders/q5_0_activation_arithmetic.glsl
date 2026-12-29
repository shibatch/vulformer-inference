#ifndef VULFORMER_Q5_0_ACTIVATION_ARITHMETIC_GLSL
#define VULFORMER_Q5_0_ACTIVATION_ARITHMETIC_GLSL

#include "activation_storage.glsl"

// Only native Float16 Performance keeps operands narrow through the Q5_0
// product; all other storage/mode pairs retain their Float32 product contract.
#if VULFORMER_INPUT_STORAGE == 1 && VULFORMER_OUTPUT_STORAGE == 1 && \
    VULFORMER_COMPUTATION_MODE == 0
#define Q5_0_INPUT_SCALAR float16_t
#define Q5_0_INPUT_VEC4 f16vec4
#define Q5_0_BLOCK_SCALE float16_t

// Decodes the GGUF binary16 scale directly into Float16 without Int16 support.
float16_t q5_0_decode_scale(uint packed_scale) {
    return unpackFloat2x16(packed_scale & 0xffffu).x;
}

// Retains one native Float16 input without an eager Float32 conversion.
float16_t q5_0_load_scalar(float16_t value) { return value; }

// Retains four native Float16 inputs for the decoded-weight product.
f16vec4 q5_0_load_vector(f16vec4 value) { return value; }

// Keeps finite overflow bounded at both narrow multiplication boundaries.
float16_t q5_0_saturate(float16_t value) {
    const float16_t limit = float16_t(65504.0);
    return clamp(value, -limit, limit);
}

// Uses the same product rule as the vector paths in scalar-row-tiled shaders.
float q5_0_product_scalar(float16_t weight, float16_t activation) {
    return float(q5_0_saturate(weight * activation));
}

// Saturates each narrow product before widening so opposite finite inputs
// cannot turn a cancelling FP32 accumulation into Inf + -Inf and then NaN.
vec4 q5_0_product(ivec4 decoded, f16vec4 activation,
                 float16_t scale) {
    const f16vec4 limit = f16vec4(float16_t(65504.0));
    const f16vec4 weight = clamp(f16vec4(decoded) * scale, -limit, limit);
    return vec4(clamp(weight * activation, -limit, limit));
}

// The scale is already included in each narrow product on this route.
VULFORMER_NUMERIC_PRECISE float q5_0_finish_block(float16_t scale,
                                                 vec4 sum) {
    return (sum.x + sum.y) + (sum.z + sum.w);
}
#else
#define Q5_0_INPUT_SCALAR float
#define Q5_0_INPUT_VEC4 vec4
#define Q5_0_BLOCK_SCALE float

// Decodes the GGUF binary16 scale for the Float32 arithmetic contract.
float q5_0_decode_scale(uint packed_scale) {
    return unpackHalf2x16(packed_scale & 0xffffu).x;
}

// Widens one input for Float32 arithmetic outside the native-half route.
float q5_0_load_scalar(VULFORMER_INPUT_SCALAR value) {
    return vulformer_load_activation(value);
}

// Widens one input vector for Float32 arithmetic outside the native-half route.
vec4 q5_0_load_vector(VULFORMER_INPUT_VEC4 value) {
    return vulformer_load_activation_vec4(value);
}

// Applies a decoded Q5_0 integer vector under the Float32 product contract.
vec4 q5_0_product(ivec4 decoded, vec4 activation, float scale) {
    return vec4(decoded) * activation;
}

// The Float32 route applies the binary16 block scale after accumulation.
VULFORMER_NUMERIC_PRECISE float q5_0_finish_block(float scale,
                                                 vec4 sum) {
    return scale * ((sum.x + sum.y) + (sum.z + sum.w));
}
#endif

#endif
