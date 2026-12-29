// Common scalar embedding ABI, checked group-major addressing and scaling.
// Entry shaders supply only the retained source scalar loader.
layout(local_size_x = 256) in;
layout(push_constant) uniform PushConstants {
    uint rows;
    uint vocabulary_size;
    uint hidden_width;
    uint token_offset;
    uint embedding_offset;
    uint output_offset;
    uint embedding_row_stride;
    uint embedding_column_offset;
    uint output_group_width;
    float output_scale;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    uvec2 embedding_address;
    uvec2 argument_address;
#ifdef VULFORMER_FIXED_STORAGE_DIRECT
    uvec2 token_address;
    uvec2 output_address;
#endif
#endif
} params;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_fp32.glsl"
uvec2 embedding_token_pointer;
uvec2 embedding_output_pointer;
uvec2 embedding_table_pointer;
#ifndef VULFORMER_FIXED_STORAGE_DIRECT
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 3
#include "invocation_operand_arguments.glsl"
#endif
// Resolve each invocation operand once, including the model table.
void initialize_embedding_operands() {
#ifdef VULFORMER_FIXED_STORAGE_DIRECT
    embedding_token_pointer = params.token_address;
    embedding_output_pointer = params.output_address;
    embedding_table_pointer = params.embedding_address;
#else
    vulformer_initialize_invocation_frame();
    embedding_token_pointer = vulformer_invocation_pointer(0u);
    embedding_output_pointer = vulformer_invocation_pointer(1u);
    embedding_table_pointer = vulformer_invocation_pointer(2u);
#endif
}
#define EMBEDDING_OUTPUT_POINTER embedding_output_pointer
float load_embedding(uint index) {
#ifdef VULFORMER_FIXED_EMBEDDING_BF16
    return uintBitsToFloat(vulformer_fixed_load_u16(embedding_table_pointer, index) << 16u);
#else
    return vulformer_fixed_load_f32(embedding_table_pointer, index);
#endif
}
uint embedding_token(uint index) {
    return vulformer_fixed_load_u32(embedding_token_pointer, index);
}
void embedding_store(uint index, float value) {
#if VULFORMER_OUTPUT_STORAGE == 0
    vulformer_fixed_store_f32(EMBEDDING_OUTPUT_POINTER, index, value);
#elif VULFORMER_OUTPUT_STORAGE == 1
    vulformer_fixed_store_u16(EMBEDDING_OUTPUT_POINTER, index,
                              vulformer_float16_saturated_rne_bits(value));
#else
    vulformer_fixed_store_u16(EMBEDDING_OUTPUT_POINTER, index,
                              vulformer_bfloat16_rne_bits(value));
#endif
}
#else
#define VULFORMER_EMBEDDING_TOKEN_BINDING 0
#include "embedding_invocation_roots.glsl"
uint embedding_token(uint index) { return token_buffer.values[index]; }
void embedding_store(uint index, float value) {
    output_buffer.values[index] = vulformer_store_activation(value);
}
#endif
void main() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    initialize_embedding_operands();
#endif
    uint index = gl_GlobalInvocationID.x;
    uint count = params.rows * params.hidden_width;
    if (index >= count) return;
    uint group_elements = params.rows * params.output_group_width;
    uint group = index / group_elements;
    uint within_group = index - group * group_elements;
    uint row = within_group / params.output_group_width;
    uint column = group * params.output_group_width +
                  within_group - row * params.output_group_width;
    uint token_offset =
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
        0u;
#else
        vulformer_embedding_token_root(params.token_offset);
#endif
    uint output_offset =
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
        0u;
#else
        vulformer_embedding_output_root(params.output_offset);
#endif
    uint token = embedding_token(token_offset + row);
    if (token >= params.vocabulary_size) return;
    float value = load_embedding(params.embedding_offset +
        token * params.embedding_row_stride +
        params.embedding_column_offset + column);
    float scale = params.output_scale;
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && !defined(VULFORMER_FIXED_STORAGE_DIRECT)
    scale = vulformer_fixed_load_f32(vulformer_invocation_frame_address(), 6u);
#endif
    embedding_store(output_offset + index, scale * value);
}
