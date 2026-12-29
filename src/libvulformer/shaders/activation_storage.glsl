#ifndef VULFORMER_ACTIVATION_STORAGE_GLSL
#define VULFORMER_ACTIVATION_STORAGE_GLSL

#ifndef VULFORMER_INPUT_STORAGE
#ifdef VULFORMER_ACTIVATION_STORAGE
#define VULFORMER_INPUT_STORAGE VULFORMER_ACTIVATION_STORAGE
#else
#define VULFORMER_INPUT_STORAGE 0
#endif
#endif
#ifndef VULFORMER_OUTPUT_STORAGE
#ifdef VULFORMER_ACTIVATION_STORAGE
#define VULFORMER_OUTPUT_STORAGE VULFORMER_ACTIVATION_STORAGE
#else
#define VULFORMER_OUTPUT_STORAGE 0
#endif
#endif
#ifndef VULFORMER_COMPUTATION_MODE
#define VULFORMER_COMPUTATION_MODE 0
#endif

#if VULFORMER_COMPUTATION_MODE == 1
#extension GL_EXT_spirv_intrinsics : require
// Correctness modules request the exact Float32 modes checked by the selected
// device capability snapshot before any service or pipeline is published.
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 32);
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4466], 4461, 32);
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4467], 4462, 32);
// Correctness NoContraction decorations are applied by the SPIR-V build step.
#define VULFORMER_NUMERIC_PRECISE precise
#else
// Performance leaves contraction and reassociation to the shader compiler.
#define VULFORMER_NUMERIC_PRECISE
#endif

#if VULFORMER_INPUT_STORAGE == 1 || VULFORMER_OUTPUT_STORAGE == 1
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#if VULFORMER_INPUT_STORAGE == 2 || VULFORMER_OUTPUT_STORAGE == 2
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#endif
#if VULFORMER_INPUT_STORAGE == 3 || VULFORMER_OUTPUT_STORAGE == 3
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_bfloat16 : require
#endif

#if VULFORMER_INPUT_STORAGE == 0
#define VULFORMER_INPUT_SCALAR float
#define VULFORMER_INPUT_VEC4 vec4
float vulformer_load_activation(float value) { return value; }
vec4 vulformer_load_activation_vec4(vec4 value) { return value; }
#elif VULFORMER_INPUT_STORAGE == 1
#define VULFORMER_INPUT_SCALAR float16_t
#define VULFORMER_INPUT_VEC4 f16vec4
float vulformer_load_activation(float16_t value) { return float(value); }
vec4 vulformer_load_activation_vec4(f16vec4 value) { return vec4(value); }
#elif VULFORMER_INPUT_STORAGE == 2
#define VULFORMER_INPUT_SCALAR uint16_t
#define VULFORMER_INPUT_VEC4 u16vec4
float vulformer_load_activation(uint16_t value) {
    return uintBitsToFloat(uint(value) << 16u);
}
vec4 vulformer_load_activation_vec4(u16vec4 value) {
    return vec4(vulformer_load_activation(value.x),
                vulformer_load_activation(value.y),
                vulformer_load_activation(value.z),
                vulformer_load_activation(value.w));
}
#elif VULFORMER_INPUT_STORAGE == 3
#define VULFORMER_INPUT_SCALAR bfloat16_t
#define VULFORMER_INPUT_VEC4 bf16vec4
float vulformer_load_activation(bfloat16_t value) { return float(value); }
vec4 vulformer_load_activation_vec4(bf16vec4 value) { return vec4(value); }
#else
#error Unsupported VULFORMER_INPUT_STORAGE
#endif

#if VULFORMER_OUTPUT_STORAGE == 2 || VULFORMER_OUTPUT_STORAGE == 3 || VULFORMER_INPUT_STORAGE == 2 || VULFORMER_INPUT_STORAGE == 3
// Native BF16 narrowing need not use RNE. Resolve the retained representation
// once in integer bits for both implementations, including quiet NaN payloads.
uint vulformer_bfloat16_rne_bits(float value) {
    uint bits = floatBitsToUint(value);
    // IEEE magnitudes above infinity are NaNs. Keep this one integer
    // comparison: splitting exponent/mantissa tests miscompiles on RTX and
    // lets a canonical all-ones NaN overflow the rounding addition to zero.
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return (bits >> 16u) | 0x0040u;
    bits += 0x7fffu + ((bits >> 16u) & 1u);
    return bits >> 16u;
}
#endif

#if VULFORMER_INPUT_STORAGE == 1 || VULFORMER_OUTPUT_STORAGE == 1
float16_t vulformer_narrow_float16(float value) {
#if VULFORMER_COMPUTATION_MODE == 0
    // Performance storage saturates finite overflow without hiding NaN/Inf.
    if (!isnan(value) && !isinf(value))
        value = clamp(value, -65504.0, 65504.0);
#endif
    return float16_t(value);
}
#endif

#if VULFORMER_OUTPUT_STORAGE == 1
uint vulformer_float16_saturated_rne_bits(float value) {
    // Fixed storage writes halfwords through integer words. Native f16 stores
    // and packHalf2x16 can disagree at midpoints on supported drivers.
    uint bits = floatBitsToUint(value);
    uint sign = (bits >> 16u) & 0x8000u;
    uint exponent = (bits >> 23u) & 255u;
    uint fraction = bits & 0x7fffffu;
    if (exponent == 255u) {
        if (fraction == 0u)
            return sign | 0x7c00u;
        // NaN payloads are implementation-dependent. Match the ordinary
        // typed store on this device; finite values use explicit RNE below.
        return packHalf2x16(vec2(float(vulformer_narrow_float16(value)), 0.0)) &
               65535u;
    }
    uint magnitude = bits & 0x7fffffffu;
#if VULFORMER_COMPUTATION_MODE == 0
    magnitude = min(magnitude, 0x477fe000u);
#endif
    exponent = (magnitude >> 23u) & 255u;
    fraction = magnitude & 0x7fffffu;
    int unbiased = int(exponent) - 127;
    if (unbiased > 15)
        return sign | 0x7c00u;
    if (unbiased < -14) {
        if (unbiased < -25)
            return sign;
        uint shift = uint(-unbiased - 1);
        uint significand = fraction | 0x800000u;
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        return sign | (truncated + uint(remainder > halfway ||
                          (remainder == halfway && (truncated & 1u) != 0u)));
    }
    uint half_exponent = uint(unbiased + 15);
    uint half_fraction = fraction >> 13u;
    uint remainder = fraction & 0x1fffu;
    half_fraction += uint(remainder > 0x1000u ||
                          (remainder == 0x1000u && (half_fraction & 1u) != 0u));
    if (half_fraction == 0x400u) {
        half_fraction = 0u;
        ++half_exponent;
    }
    return sign | (half_exponent >= 0x1fu ? 0x7c00u
                                          : (half_exponent << 10u) | half_fraction);
}
#endif

#if VULFORMER_OUTPUT_STORAGE == 0
#define VULFORMER_OUTPUT_SCALAR float
float vulformer_store_activation(float value) { return value; }
#elif VULFORMER_OUTPUT_STORAGE == 1
#define VULFORMER_OUTPUT_SCALAR float16_t
float16_t vulformer_store_activation(float value) {
    return vulformer_narrow_float16(value);
}
#elif VULFORMER_OUTPUT_STORAGE == 2
#define VULFORMER_OUTPUT_SCALAR uint16_t
uint16_t vulformer_store_activation(float value) {
    return uint16_t(vulformer_bfloat16_rne_bits(value));
}
#elif VULFORMER_OUTPUT_STORAGE == 3
#define VULFORMER_OUTPUT_SCALAR bfloat16_t
bfloat16_t vulformer_store_activation(float value) {
    // This conversion is exact: the Float32 operand is already a BF16 value.
    return bfloat16_t(uintBitsToFloat(vulformer_bfloat16_rne_bits(value) << 16u));
}
#else
#error Unsupported VULFORMER_OUTPUT_STORAGE
#endif

// Fused consumers preserve source-defined retained boundaries without writing
// an otherwise dead temporary tensor. Use the same RNE/saturation as stores.
float vulformer_round_input(float value) {
#if VULFORMER_INPUT_STORAGE == 1
    // Register-only narrow/widen (including pack/unpack) may be promoted.
    // Resolve binary16 RNE in integer bits so this retained boundary survives
    // without allocating or writing a temporary activation buffer.
    uint bits = floatBitsToUint(value);
    uint sign = bits & 0x80000000u;
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u)
        return magnitude > 0x7f800000u
            ? uintBitsToFloat(bits | 0x00400000u) : value;
#if VULFORMER_COMPUTATION_MODE == 0
    magnitude = min(magnitude, 0x477fe000u); // finite saturation at 65504
#endif
    if (magnitude >= 0x38800000u) {
        magnitude += 0xfffu + ((magnitude >> 13u) & 1u);
        return uintBitsToFloat(sign | (magnitude & 0xffffe000u));
    }
    if (magnitude <= 0x33000000u)
        return uintBitsToFloat(sign); // half the least subnormal, ties to zero
    uint shift = 126u - (magnitude >> 23u);
    uint significand = (magnitude & 0x007fffffu) | 0x00800000u;
    uint retained = (significand + (1u << (shift - 1u)) - 1u +
                     ((significand >> shift) & 1u)) >> shift;
    float expanded = float(retained) * (1.0 / 16777216.0);
    return uintBitsToFloat(sign | floatBitsToUint(expanded));
#elif VULFORMER_INPUT_STORAGE == 2 || VULFORMER_INPUT_STORAGE == 3
    return uintBitsToFloat(vulformer_bfloat16_rne_bits(value) << 16u);
#else
    return value;
#endif
}

// Mixed residuals read their retained left operand in the destination format.
float vulformer_load_output(VULFORMER_OUTPUT_SCALAR value) {
#if VULFORMER_OUTPUT_STORAGE == 2
    return uintBitsToFloat(uint(value) << 16u);
#else
    return float(value);
#endif
}

#if VULFORMER_INPUT_STORAGE == VULFORMER_OUTPUT_STORAGE
#define VULFORMER_ACTIVATION_SCALAR VULFORMER_INPUT_SCALAR
#endif

#endif
