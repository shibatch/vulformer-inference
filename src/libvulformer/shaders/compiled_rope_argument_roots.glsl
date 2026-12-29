// All eight data pointers, including rotary tables, belong to this invocation.
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_activation.glsl"
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 8
#define VULFORMER_INVOCATION_ARGUMENT_ADDRESS params.pointers[0]
#include "invocation_operand_arguments.glsl"
layout(constant_id = 11) const bool compiled_rope_current_arguments = false;
uvec2 compiled_rope_pointers[8];
void initialize_compiled_rope_operands() {
    if (compiled_rope_current_arguments) vulformer_initialize_invocation_frame();
    for (uint port = 0u; port < 8u; ++port)
        compiled_rope_pointers[port] = compiled_rope_current_arguments
            ? vulformer_invocation_pointer(port) : params.pointers[port];
}
#define QUERY_BASE 0u
#define KEY_BASE 0u
#define PARAMETER_BASE 0u
#define QUERY_OUTPUT_BASE 0u
#define KEY_OUTPUT_BASE 0u
#define ROPE_QUERY_AT(index) vulformer_fixed_load_activation(compiled_rope_pointers[0], (index))
#define ROPE_KEY_AT(index) vulformer_fixed_load_activation(compiled_rope_pointers[1], (index))
#define ROPE_PARAMETER_AT(index) vulformer_fixed_load_u32(compiled_rope_pointers[2], (index))
#define ROPE_COSINE_AT(index) vulformer_fixed_load_f32(compiled_rope_pointers[5], (index))
#define ROPE_SINE_AT(index) vulformer_fixed_load_f32(compiled_rope_pointers[6], (index))
#define ROPE_STORE_QUERY(index, value) vulformer_fixed_store_activation(compiled_rope_pointers[3], (index), (value))
#define ROPE_STORE_KEY(index, value) vulformer_fixed_store_activation(compiled_rope_pointers[4], (index), (value))

// Every row carries its request's actual step end, including padded/cohort rows.
// Neither start position nor physical row count selects a model-global table.
uint compiled_rope_table_index(uint row, uint position, uint pair) {
    uint base = 0u;
    if (params.original_context_length != 0u &&
        vulformer_fixed_load_u32(compiled_rope_pointers[7], row)
            > params.original_context_length)
        base = params.long_table_offset;
    return base + position * (params.rotary_dimension / 2u) + pair;
}
