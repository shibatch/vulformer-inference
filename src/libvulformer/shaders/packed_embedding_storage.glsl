// Packed embedding decoders share one physical-pointer boundary.  The format
// shaders retain their decoding arithmetic and output order.
#ifndef VULFORMER_PACKED_EMBEDDING_STORAGE
#define VULFORMER_PACKED_EMBEDDING_STORAGE
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_fp32.glsl"
uvec2 packed_embedding_pointers[3];
#ifndef VULFORMER_FIXED_STORAGE_DIRECT
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 3
#define VULFORMER_INVOCATION_ARGUMENT_ADDRESS push_constants.argument_address
#include "invocation_operand_arguments.glsl"
#endif
// Hoist all payload pointers once; format decoders keep only byte arithmetic.
void initialize_packed_embedding_operands() {
#ifdef VULFORMER_FIXED_STORAGE_DIRECT
    packed_embedding_pointers[0] = push_constants.token_address;
    packed_embedding_pointers[1] = push_constants.output_address;
    packed_embedding_pointers[2] = push_constants.weight_address;
#else
    vulformer_initialize_invocation_frame();
    for (uint port = 0u; port < 3u; ++port)
        packed_embedding_pointers[port] = vulformer_invocation_pointer(port);
#endif
}
#define VULFORMER_PACKED_OUTPUT_ADDRESS packed_embedding_pointers[1]
uint embedding_weight_word(uint index) {
    return vulformer_fixed_load_u32(packed_embedding_pointers[2], index);
}
uint embedding_token(uint index) {
    return vulformer_fixed_load_u32(packed_embedding_pointers[0], index);
}
void embedding_store(uint index, float value) {
#if VULFORMER_OUTPUT_STORAGE == 0
    vulformer_fixed_store_f32(VULFORMER_PACKED_OUTPUT_ADDRESS, index, value);
#elif VULFORMER_OUTPUT_STORAGE == 1
    vulformer_fixed_store_u16(VULFORMER_PACKED_OUTPUT_ADDRESS, index,
                              vulformer_float16_saturated_rne_bits(value));
#else
    vulformer_fixed_store_u16(VULFORMER_PACKED_OUTPUT_ADDRESS, index,
                              vulformer_bfloat16_rne_bits(value));
#endif
}
#else
void initialize_packed_embedding_operands() {}
uint embedding_weight_word(uint index) { return weight_buffer.words[index]; }
uint embedding_token(uint index) {
    return token_buffer.values[vulformer_embedding_token_root(push_constants.token_offset) + index];
}
void embedding_store(uint index, float value) {
    output_buffer.values[vulformer_embedding_output_root(push_constants.output_offset) + index] =
        vulformer_store_activation(value);
}
#endif

float embedding_output_scale() {
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && !defined(VULFORMER_FIXED_STORAGE_DIRECT)
    return vulformer_fixed_load_f32(vulformer_invocation_frame_address(), 6u);
#else
    return uintBitsToFloat(push_constants.output_scale_bits);
#endif
}
#endif
