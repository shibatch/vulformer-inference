#ifndef VULFORMER_ROPE_STORAGE_OPERANDS
#define VULFORMER_ROPE_STORAGE_OPERANDS
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_activation.glsl"
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 6
#define VULFORMER_INVOCATION_ARGUMENT_ADDRESS params.pointers[0]
#include "invocation_operand_arguments.glsl"
layout(constant_id = 11) const bool rope_current_arguments = false;
uvec2 rope_pointers[6];
// Load current complete pointers once; both modes share the same arithmetic.
void initialize_rope_operands() {
    if (rope_current_arguments) vulformer_initialize_invocation_frame();
    for (uint port = 0u; port < 6u; ++port)
        rope_pointers[port] = rope_current_arguments
            ? vulformer_invocation_pointer(port) : params.pointers[port];
}
#define ROPE_QUERY(index) vulformer_fixed_load_activation(rope_pointers[0], (index))
#define ROPE_KEY(index) vulformer_fixed_load_activation(rope_pointers[1], (index))
#define ROPE_COSINE(index) vulformer_fixed_load_f32(rope_pointers[2], (index))
#define ROPE_SINE(index) vulformer_fixed_load_f32(rope_pointers[3], (index))
#define ROPE_STORE_QUERY(index, value) vulformer_fixed_store_activation(rope_pointers[4], (index), (value))
#define ROPE_STORE_KEY(index, value) vulformer_fixed_store_activation(rope_pointers[5], (index), (value))
#endif
