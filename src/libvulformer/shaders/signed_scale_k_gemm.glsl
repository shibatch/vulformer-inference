#extension GL_GOOGLE_include_directive : require
#include "activation_storage.glsl"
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
    uint M; uint K; uint N; uint n_begin; uint n_end;
    uint input_row_stride_elements; uint weight_row_stride_bytes;
    uint output_row_stride_elements; uint has_bias; uint logical_weight_bytes;
    uint scale_row_stride_bytes; uint logical_scale_bytes;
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

uint load_byte(uint offset) {
    uint word = vulformer_projection_weight_word(offset >> 2u);
    return (word >> ((offset & 3u) * 8u)) & 255u;
}

// Reconstruct one segment-relative word from adjacent resident words.
uint merge_aligned_words(uint low, uint high, uint shift) {
    return shift == 0u ? low : (low >> shift) | (high << (32u - shift));
}

uint f16_bits_to_f32(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exponent = (h >> 10u) & 31u;
    uint mantissa = h & 1023u;
    if (exponent == 0u) {
        if (mantissa == 0u) return sign;
        uint e = 113u;
        while ((mantissa & 1024u) == 0u) { mantissa <<= 1u; e -= 1u; }
        return sign | (e << 23u) | ((mantissa & 1023u) << 13u);
    }
    if (exponent == 31u) return sign | 0x7f800000u | (mantissa << 13u);
    return sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
}

void main() {
    vulformer_initialize_projection_weights();
    uint n = push_constants.n_begin + gl_GlobalInvocationID.x;
    if (n >= push_constants.n_end || VULFORMER_INVALID_ACTIVE_M) return;
    // One invocation owns one output column and all of its row accumulators.
    precise float accumulators[ACTIVE_M];
    for (uint m = 0u; m < VULFORMER_ACTIVE_ROWS; ++m) {
        accumulators[m] =
            push_constants.has_bias != 0u ?
                vulformer_projection_bias_value(VULFORMER_BIAS_INDEX(n)) : 0.0;
    }
    uint row = VULFORMER_BLOCK_OFFSET(n * push_constants.weight_row_stride_bytes);
    for (uint block_k = 0u; block_k < push_constants.K; block_k += 256u) {
        uint block = row + (block_k >> 8u) * VULFORMER_QK_BLOCK_BYTES;
        if (block + VULFORMER_QK_BLOCK_BYTES > VULFORMER_BLOCK_LIMIT(push_constants.logical_weight_bytes)) return;
        uint d_bits = load_byte(block + VULFORMER_QK_DELTA_OFFSET) | (load_byte(block + (VULFORMER_QK_DELTA_OFFSET + 1u)) << 8u);
        float d = uintBitsToFloat(f16_bits_to_f32(d_bits));
        for (uint half_index = 0u; half_index < 2u; ++half_index) {
            for (uint group = 0u; group < 4u; ++group) {
                for (uint segment = 0u; segment < 2u; ++segment) {
                    uint scale_index = half_index * 8u + group * 2u + segment;
#if VULFORMER_QK_FORMAT == 11
                    int scale = vulformer_q3_scale(
                        load_byte(block + 96u + (scale_index & 7u)),
                        load_byte(block + 104u + (scale_index & 3u)), scale_index);
#else
                    uint scale_byte = load_byte(block + 192u + scale_index);
                    int scale = scale_byte < 128u ? int(scale_byte) : int(scale_byte) - 256;
#endif
                    precise float ds = d * float(scale);

                    // The low-nibble and high-plane bytes are contiguous for
                    // this 16-value segment. Retain their covering words once
                    // instead of reloading one storage word for every byte.
                    uint lane_base = segment * 16u;
#if VULFORMER_QK_FORMAT == 11
                    uint low_base = block + 32u + half_index * 32u + lane_base;
                    uint high_base = block + lane_base;
#else
                    uint low_base = block + half_index * 64u +
                        (group & 1u) * 32u + lane_base;
                    uint high_base = block + 128u + half_index * 32u + lane_base;
#endif
                    uint low_aligned = low_base >> 2u;
                    uint high_aligned = high_base >> 2u;
                    uint shift = (low_base & 3u) * 8u;
                    uint low_word0 = vulformer_projection_weight_word(low_aligned);
                    uint low_word1 = vulformer_projection_weight_word(low_aligned + 1u);
                    uint low_word2 = vulformer_projection_weight_word(low_aligned + 2u);
                    uint low_word3 = vulformer_projection_weight_word(low_aligned + 3u);
                    uint low_word4 = vulformer_projection_weight_word(low_aligned + 4u);
                    uint high_word0 = vulformer_projection_weight_word(high_aligned);
                    uint high_word1 = vulformer_projection_weight_word(high_aligned + 1u);
                    uint high_word2 = vulformer_projection_weight_word(high_aligned + 2u);
                    uint high_word3 = vulformer_projection_weight_word(high_aligned + 3u);
                    uint high_word4 = vulformer_projection_weight_word(high_aligned + 4u);
                    uint low_chunk0 = merge_aligned_words(low_word0, low_word1, shift);
                    uint low_chunk1 = merge_aligned_words(low_word1, low_word2, shift);
                    uint low_chunk2 = merge_aligned_words(low_word2, low_word3, shift);
                    uint low_chunk3 = merge_aligned_words(low_word3, low_word4, shift);
                    uint high_chunk0 = merge_aligned_words(high_word0, high_word1, shift);
                    uint high_chunk1 = merge_aligned_words(high_word1, high_word2, shift);
                    uint high_chunk2 = merge_aligned_words(high_word2, high_word3, shift);
                    uint high_chunk3 = merge_aligned_words(high_word3, high_word4, shift);
                    for (uint segment_lane = 0u; segment_lane < 16u; ++segment_lane) {
                        uint lane = lane_base + segment_lane;
                        uint k = block_k + half_index * 128u + group * 32u + lane;
                        if (k >= push_constants.K) break;
                        uint word_lane = segment_lane >> 2u;
                        uint low_word = word_lane == 0u ? low_chunk0 :
                            word_lane == 1u ? low_chunk1 :
                            word_lane == 2u ? low_chunk2 : low_chunk3;
                        uint high_word = word_lane == 0u ? high_chunk0 :
                            word_lane == 1u ? high_chunk1 :
                            word_lane == 2u ? high_chunk2 : high_chunk3;
                        uint byte_shift = (segment_lane & 3u) * 8u;
                        uint low_byte = (low_word >> byte_shift) & 255u;
                        uint high_byte = (high_word >> byte_shift) & 255u;
#if VULFORMER_QK_FORMAT == 11
                        int quant = vulformer_q3_code(low_byte, high_byte,
                                                       half_index * 4u + group);
#else
                        uint low = group < 2u ? low_byte & 15u : low_byte >> 4u;
                        uint high = (high_byte >> (2u * group)) & 3u;
                        int quant = int(low | (high << 4u)) - 32;
#endif
                        precise float decoded_weight = ds * float(quant);
                        for (uint m = 0u; m < VULFORMER_ACTIVE_ROWS; ++m) {
                            precise float product = load_input_activation(VULFORMER_INPUT_INDEX(m * push_constants.input_row_stride_elements + k)) * decoded_weight;
                            accumulators[m] = accumulators[m] + product;
                        }
                    }
                }
            }
        }
    }
    for (uint m = 0u; m < VULFORMER_ACTIVE_ROWS; ++m) {
        store_output_activation(VULFORMER_OUTPUT_INDEX(m * push_constants.output_row_stride_elements + n), accumulators[m]);
    }
}
