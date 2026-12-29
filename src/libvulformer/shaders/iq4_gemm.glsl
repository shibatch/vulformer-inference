#include "activation_storage.glsl"
#include "iq4_codebook.glsl"
// Correctness NoContraction decorations are applied by the SPIR-V build step.
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
#ifndef ACTIVE_M
#error ACTIVE_M must be defined by the build
#endif
#ifdef VULFORMER_DYNAMIC_M
#define VULFORMER_ACTIVE_ROWS push_constants.M
#define VULFORMER_INVALID_ACTIVE_M (push_constants.M == 0u || push_constants.M > ACTIVE_M)
#else
#define VULFORMER_ACTIVE_ROWS ACTIVE_M
#define VULFORMER_INVALID_ACTIVE_M (push_constants.M != ACTIVE_M)
#endif
#include "projection_weight_bias_buffers.glsl"
#include "projection_activation_buffers.glsl"

layout(push_constant) uniform PushConstants {
    uint M; uint K; uint N; uint n_begin; uint n_end; uint input_row_stride_elements;
    uint weight_row_stride_bytes; uint output_row_stride_elements; uint has_bias;
    uint logical_weight_bytes; uint scale_row_stride_bytes; uint logical_scale_bytes;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#ifndef VULFORMER_FIXED_GROUPED
    uvec2 argument_address;
    uvec2 weight_address;
    uvec2 bias_address;
#endif
#endif
#ifdef VULFORMER_DEVICE_ACTIVE_ROWS
    uint device_active_row_offset; uint device_active_row_begin;
    uint device_active_row_capacity; uint device_active_row_tile_capacity;
#endif
#include "grouped_expert_parameters.glsl"
} push_constants;
#include "device_active_rows.glsl"
#include "grouped_expert_rows.glsl"
#include "projection_weight_bias_access.glsl"
uint load_byte(uint offset) { uint word = vulformer_projection_weight_word(offset >> 2u); return (word >> ((offset & 3u) * 8u)) & 255u; }
uint binary16_to_binary32_bits(uint value) {
    uint sign = (value & 0x8000u) << 16u; uint exponent = (value >> 10u) & 31u; uint mantissa = value & 1023u;
    if (exponent == 0u) { if (mantissa == 0u) return sign; uint exponent32 = 113u; while ((mantissa & 1024u) == 0u) { mantissa <<= 1u; exponent32 -= 1u; } return sign | (exponent32 << 23u) | ((mantissa & 1023u) << 13u); }
    if (exponent == 31u) return sign | 0x7f800000u | (mantissa << 13u);
    return sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
}
void main() {
    vulformer_initialize_projection_weights();
    uint n = push_constants.n_begin + gl_GlobalInvocationID.x;
    if (n >= push_constants.n_end || VULFORMER_INVALID_ACTIVE_M) return;
    precise float accumulators[ACTIVE_M];
    for (uint m = 0u; m < VULFORMER_ACTIVE_ROWS; ++m) { accumulators[m] = push_constants.has_bias != 0u ? vulformer_projection_bias_value(VULFORMER_BIAS_INDEX(n)) : 0.0; }
    uint row = VULFORMER_BLOCK_OFFSET(n * push_constants.weight_row_stride_bytes);
    const uint block_values = IQ4_XS != 0 ? 256u : 32u;
    const uint block_bytes = IQ4_XS != 0 ? 136u : 18u;
    for (uint block_k = 0u; block_k < push_constants.K; block_k += block_values) {
        uint block = row + (block_k / block_values) * block_bytes;
        if (block + block_bytes > VULFORMER_BLOCK_LIMIT(push_constants.logical_weight_bytes)) return;
        uint scale_bits = load_byte(block) | (load_byte(block + 1u) << 8u);
        float scale = uintBitsToFloat(binary16_to_binary32_bits(scale_bits));
        for (uint lane = 0u; lane < block_values && block_k + lane < push_constants.K; ++lane) {
            uint k = block_k + lane;
            uint within = lane & 31u;
            uint packed = IQ4_XS != 0
                ? load_byte(block + 8u + (lane >> 5u) * 16u + (within & 15u))
                : load_byte(block + 2u + (within & 15u));
            uint code = within < 16u ? packed & 15u : packed >> 4u;
            float subscale = 1.0;
            if (IQ4_XS != 0) {
                uint group = lane >> 5u;
                uint high = load_byte(block + 2u) | (load_byte(block + 3u) << 8u);
                uint low = (load_byte(block + 4u + (group >> 1u)) >> (4u * (group & 1u))) & 15u;
                subscale = float(int(low | (((high >> (2u * group)) & 3u) << 4u)) - 32);
            }
            precise float decoded_weight = (scale * subscale) * float(iq4_codebook_value(code));
            for (uint m = 0u; m < VULFORMER_ACTIVE_ROWS; ++m) { precise float product = load_input_activation(VULFORMER_INPUT_INDEX(m * push_constants.input_row_stride_elements + k)) * decoded_weight;
                accumulators[m] = accumulators[m] + product;
            }
        }
    }
    for (uint m = 0u; m < VULFORMER_ACTIVE_ROWS; ++m) { store_output_activation(VULFORMER_OUTPUT_INDEX(m * push_constants.output_row_stride_elements + n), accumulators[m]); }
}
