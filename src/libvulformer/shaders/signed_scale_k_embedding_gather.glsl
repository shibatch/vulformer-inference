#extension GL_GOOGLE_include_directive : require
#include "activation_storage.glsl"
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
#include "embedding_invocation_roots.glsl"
#endif
// Correctness NoContraction decorations are applied by the SPIR-V build step.

// Q3_K and Q6_K have sixteen signed scales per 256-weight block. Their
// representation varies; row ownership, ordered accumulation and storage do not.
#if VULFORMER_QK_FORMAT == 11
#define VULFORMER_QK_BLOCK_BYTES 110u
#define VULFORMER_QK_DELTA_OFFSET 108u
#include "q3_k_decode.glsl"
#elif VULFORMER_QK_FORMAT == 14
#define VULFORMER_QK_BLOCK_BYTES 210u
#define VULFORMER_QK_DELTA_OFFSET 208u
#else
#error Unsupported signed-scale K format
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
layout(set = 0, binding = 0, std430) readonly buffer WeightBuffer { uint words[]; } weight_buffer;
#endif
layout(push_constant) uniform PushConstants {
    uint rows; uint vocabulary; uint width; uint total_elements;
    uint weight_row_stride_bytes; uint logical_weight_bytes;
    uint token_offset; uint output_offset; uint output_group_width;
    uint output_scale_bits;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    uvec2 weight_address;
    uvec2 argument_address;
    uvec2 token_address;
    uvec2 output_address;
#endif
} push_constants;
#include "packed_embedding_storage.glsl"

uint load_byte(uint offset) {
    const uint word = embedding_weight_word(offset >> 2u);
    return (word >> ((offset & 3u) * 8u)) & 255u;
}

uint binary16_to_binary32_bits(uint value) {
    const uint sign = (value & 0x8000u) << 16u;
    uint exponent = (value >> 10u) & 31u;
    uint mantissa = value & 1023u;
    if (exponent == 0u) {
        if (mantissa == 0u) return sign;
        uint exponent32 = 113u;
        while ((mantissa & 1024u) == 0u) { mantissa <<= 1u; exponent32 -= 1u; }
        return sign | (exponent32 << 23u) | ((mantissa & 1023u) << 13u);
    }
    if (exponent == 31u) return sign | 0x7f800000u | (mantissa << 13u);
    return sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
}

void main() {
    initialize_packed_embedding_operands();
    const uint element = gl_GlobalInvocationID.x;
    if (element >= push_constants.total_elements) return;
    const uint group_elements = push_constants.rows * push_constants.output_group_width;
    const uint output_group = element / group_elements;
    const uint within_group = element - output_group * group_elements;
    const uint row = within_group / push_constants.output_group_width;
    const uint k = output_group * push_constants.output_group_width +
        within_group - row * push_constants.output_group_width;
    const uint token = embedding_token(row);
    if (token >= push_constants.vocabulary) return;
    const uint block_k = k & 255u;
    const uint block = token * push_constants.weight_row_stride_bytes +
        (k >> 8u) * VULFORMER_QK_BLOCK_BYTES;
    if (block + VULFORMER_QK_BLOCK_BYTES > push_constants.logical_weight_bytes) return;
    const uint d_bits = load_byte(block + VULFORMER_QK_DELTA_OFFSET) |
        (load_byte(block + (VULFORMER_QK_DELTA_OFFSET + 1u)) << 8u);
    const float d = uintBitsToFloat(binary16_to_binary32_bits(d_bits));
    const uint half_index = block_k >> 7u;
    const uint group = (block_k >> 5u) & 3u;
    const uint lane = block_k & 31u;
    const uint segment = lane >> 4u;
    const uint scale_index = half_index * 8u + group * 2u + segment;
#if VULFORMER_QK_FORMAT == 11
    const int scale = vulformer_q3_scale(
        load_byte(block + 96u + (scale_index & 7u)),
        load_byte(block + 104u + (scale_index & 3u)), scale_index);
    const int quant = vulformer_q3_code(
        load_byte(block + 32u + half_index * 32u + lane),
        load_byte(block + lane), half_index * 4u + group);
#else
    const uint scale_byte = load_byte(block + 192u + scale_index);
    const int scale = scale_byte < 128u ? int(scale_byte) : int(scale_byte) - 256;
    const uint low_byte = load_byte(
        block + half_index * 64u + (group & 1u) * 32u + lane);
    const uint low = group < 2u ? low_byte & 15u : low_byte >> 4u;
    const uint high = (load_byte(block + 128u + half_index * 32u + lane) >>
        (2u * group)) & 3u;
    const int quant = int(low | (high << 4u)) - 32;
#endif
    embedding_store(element, embedding_output_scale() *
                                   d * float(scale) * float(quant));
}
