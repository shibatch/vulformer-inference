// Shared token/output root ABI for scalar and packed embedding gathers.
// Table decoding and group-major output geometry stay with their source owner.
#ifndef VULFORMER_EMBEDDING_INVOCATION_ROOTS
#define VULFORMER_EMBEDDING_INVOCATION_ROOTS
#ifndef VULFORMER_EMBEDDING_TOKEN_BINDING
#define VULFORMER_EMBEDDING_TOKEN_BINDING 1
#endif
#ifdef VULFORMER_INVOCATION_OPERANDS
layout(constant_id = 0) const uint token_window_count = 1u;
layout(constant_id = 1) const uint output_window_count = 1u;
layout(set = 0, binding = VULFORMER_EMBEDDING_TOKEN_BINDING, std430)
readonly buffer TokenWindow { uint values[]; }
    token_windows[token_window_count];
layout(set = 0, binding = 2, std430) writeonly buffer OutputWindow {
    VULFORMER_OUTPUT_SCALAR values[];
} output_windows[output_window_count];
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 3
#include "invocation_operand_arguments.glsl"
#define token_buffer token_windows[vulformer_invocation_pointer(0u).x]
#define output_buffer output_windows[vulformer_invocation_pointer(1u).x]
#else
layout(set = 0, binding = VULFORMER_EMBEDDING_TOKEN_BINDING, std430)
readonly buffer TokenBuffer { uint values[]; } token_buffer;
layout(set = 0, binding = 2, std430) writeonly buffer OutputBuffer {
    VULFORMER_OUTPUT_SCALAR values[];
} output_buffer;
#endif
uint vulformer_embedding_token_root(uint native_offset) {
#ifdef VULFORMER_INVOCATION_OPERANDS
    return vulformer_invocation_offset(0u);
#else
    return native_offset;
#endif
}
uint vulformer_embedding_output_root(uint native_offset) {
#ifdef VULFORMER_INVOCATION_OPERANDS
    return vulformer_invocation_offset(1u);
#else
    return native_offset;
#endif
}
#endif
