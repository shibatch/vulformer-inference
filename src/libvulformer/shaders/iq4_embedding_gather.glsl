#include "activation_storage.glsl"
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
#include "embedding_invocation_roots.glsl"
#endif
// Correctness NoContraction decorations are applied by the SPIR-V build step.
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
layout(set = 0, binding = 0, std430) readonly buffer WeightBuffer { uint words[]; } weight_buffer;
#endif
layout(push_constant) uniform PushConstants { uint rows; uint vocabulary; uint width; uint total_elements; uint weight_row_stride_bytes; uint logical_weight_bytes; uint token_offset; uint output_offset; uint output_group_width; uint output_scale_bits;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    uvec2 weight_address;
    uvec2 argument_address;
    uvec2 token_address;
    uvec2 output_address;
#endif
} push_constants;
#include "packed_embedding_storage.glsl"
uint load_byte(uint offset) { uint word = embedding_weight_word(offset >> 2u); return (word >> ((offset & 3u) * 8u)) & 255u; }
#include "iq4_codebook.glsl"
uint binary16_to_binary32_bits(uint value) { uint sign = (value & 0x8000u) << 16u; uint exponent = (value >> 10u) & 31u; uint mantissa = value & 1023u; if (exponent == 0u) { if (mantissa == 0u) return sign; uint exponent32 = 113u; while ((mantissa & 1024u) == 0u) { mantissa <<= 1u; exponent32 -= 1u; } return sign | (exponent32 << 23u) | ((mantissa & 1023u) << 13u); } if (exponent == 31u) return sign | 0x7f800000u | (mantissa << 13u); return sign | ((exponent + 112u) << 23u) | (mantissa << 13u); }
void main() {
    initialize_packed_embedding_operands();
    uint element = gl_GlobalInvocationID.x;
    if (element >= push_constants.total_elements) return;
    uint group_elements = push_constants.rows * push_constants.output_group_width;
    uint output_group = element / group_elements;
    uint within_group = element - output_group * group_elements;
    uint row = within_group / push_constants.output_group_width;
    uint k = output_group * push_constants.output_group_width +
             within_group - row * push_constants.output_group_width;
    uint token = embedding_token(row);
    if (token >= push_constants.vocabulary) return;
    uint block_values = IQ4_XS != 0 ? 256u : 32u;
    uint block_bytes = IQ4_XS != 0 ? 136u : 18u;
    uint block = token * push_constants.weight_row_stride_bytes +
                 (k / block_values) * block_bytes;
    if (block + block_bytes > push_constants.logical_weight_bytes) return;
    uint scale_bits = load_byte(block) | (load_byte(block + 1u) << 8u);
    float scale = uintBitsToFloat(binary16_to_binary32_bits(scale_bits));
    uint lane = k % block_values;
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
    float value = embedding_output_scale() *
                  (scale * subscale) * float(iq4_codebook_value(code));
    embedding_store(element, value);
}
