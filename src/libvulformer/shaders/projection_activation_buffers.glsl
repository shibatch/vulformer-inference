#ifndef VULFORMER_PROJECTION_ACTIVATION_BUFFERS
#define VULFORMER_PROJECTION_ACTIVATION_BUFFERS

// Projection formats share the physical input/output access contract. Weight
// decoding and accumulation remain in the format-specific shader.
#ifndef VULFORMER_PROJECTION_INPUT_BINDING
#define VULFORMER_PROJECTION_INPUT_BINDING 1
#endif
#ifndef VULFORMER_PROJECTION_OUTPUT_BINDING
#define VULFORMER_PROJECTION_OUTPUT_BINDING 3
#endif

#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_activation.glsl"
uvec2 vulformer_invocation_pointer(uint port);
#ifdef VULFORMER_BUFFER_DEVICE_ADDRESS
#define VULFORMER_PROJECTION_ACTIVATION_POINTERS
uvec2 projection_input_pointer;
uvec2 projection_output_pointer;
#define PROJECTION_INPUT_POINTER projection_input_pointer
#define PROJECTION_OUTPUT_POINTER projection_output_pointer
#else
#define PROJECTION_INPUT_POINTER vulformer_invocation_pointer(0u)
#define PROJECTION_OUTPUT_POINTER vulformer_invocation_pointer(1u)
#endif
float load_input_activation(uint index) {
    return vulformer_fixed_load_activation(PROJECTION_INPUT_POINTER, index);
}
void store_output_activation(uint index, float value) {
    vulformer_fixed_store_activation(PROJECTION_OUTPUT_POINTER, index, value);
}
#elif defined(VULFORMER_INVOCATION_OPERANDS)
// The argument bank is declared after the projection push constants. Only the
// complete address accessor is needed here; its definition follows in the
// existing grouped/ordinary projection include. The selected argument shader
// uses this indexed form directly; a separate window shader is unnecessary.
uvec2 vulformer_invocation_pointer(uint port);
layout(constant_id = 0) const uint projection_input_window_count = 1u;
layout(constant_id = 1) const uint projection_output_window_count = 1u;
layout(set = 0, binding = VULFORMER_PROJECTION_INPUT_BINDING, std430)
    readonly buffer ProjectionInputWindow {
    VULFORMER_INPUT_SCALAR values[];
} projection_input_windows[projection_input_window_count];
layout(set = 0, binding = VULFORMER_PROJECTION_OUTPUT_BINDING, std430)
    writeonly buffer ProjectionOutputWindow {
    VULFORMER_OUTPUT_SCALAR values[];
} projection_output_windows[projection_output_window_count];
#define input_buffer projection_input_windows[vulformer_invocation_pointer(0u).x]
#define output_buffer projection_output_windows[vulformer_invocation_pointer(1u).x]
#else
layout(set = 0, binding = VULFORMER_PROJECTION_INPUT_BINDING, std430)
    readonly buffer ProjectionInputBuffer {
    VULFORMER_INPUT_SCALAR values[];
} input_buffer;
layout(set = 0, binding = VULFORMER_PROJECTION_OUTPUT_BINDING, std430)
    writeonly buffer ProjectionOutputBuffer {
    VULFORMER_OUTPUT_SCALAR values[];
} output_buffer;
#endif
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
float load_input_activation(uint index) {
    return vulformer_load_activation(input_buffer.values[index]);
}
void store_output_activation(uint index, float value) {
    output_buffer.values[index] = vulformer_store_activation(value);
}
#endif

#endif
