// Shared address ABI for retained activation consumers. The descriptor table
// is fixed command metadata; each invocation supplies index/offset pairs in
// an exclusively owned coherent bank. The current scalar form has one entry
// and publishes index zero; the same pointer ABI also serves larger tables.
#ifndef VULFORMER_INVOCATION_ACTIVATION_OPERANDS
#define VULFORMER_INVOCATION_ACTIVATION_OPERANDS

#ifndef VULFORMER_INVOCATION_INPUT_SCALAR
#define VULFORMER_INVOCATION_INPUT_SCALAR VULFORMER_INPUT_SCALAR
#endif
#ifdef VULFORMER_INVOCATION_AUX_OUTPUT
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 4
#elif defined(VULFORMER_INVOCATION_AUX_INPUT)
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 3
#else
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 2
#endif

#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#include "fixed_storage_fp32.glsl"
#else
#ifdef VULFORMER_INVOCATION_WINDOWS
layout(constant_id = 0) const uint input_window_count = 1u;
layout(constant_id = 1) const uint output_window_count = 1u;
layout(std430, binding = 0) readonly buffer InputWindow {
    VULFORMER_INVOCATION_INPUT_SCALAR input_data[];
} input_windows[input_window_count];
layout(std430, binding = 1) buffer OutputWindow {
    VULFORMER_OUTPUT_SCALAR output_data[];
} output_windows[output_window_count];
#else
layout(std430, binding = 0) readonly buffer InputBuffer {
    VULFORMER_INVOCATION_INPUT_SCALAR input_data[];
} input_buffers[1];
layout(std430, binding = 1) buffer OutputBuffer {
    VULFORMER_OUTPUT_SCALAR output_data[];
} output_buffers[1];
#endif

#ifdef VULFORMER_INVOCATION_AUX_INPUT
#ifdef VULFORMER_INVOCATION_WINDOWS
layout(constant_id = 2) const uint auxiliary_window_count = 1u;
layout(std430, binding = 2) readonly buffer AuxiliaryWindow {
    VULFORMER_INPUT_SCALAR auxiliary_data[];
} auxiliary_windows[auxiliary_window_count];
#else
layout(std430, binding = 2) readonly buffer AuxiliaryBuffer {
    VULFORMER_INPUT_SCALAR auxiliary_data[];
} auxiliary_buffers[1];
#endif
#endif

#ifdef VULFORMER_INVOCATION_AUX_OUTPUT
#ifdef VULFORMER_INVOCATION_WINDOWS
layout(constant_id = 3) const uint auxiliary_output_window_count = 1u;
layout(std430, binding = 3) buffer AuxiliaryOutputWindow {
    VULFORMER_OUTPUT_SCALAR auxiliary_output_data[];
} auxiliary_output_windows[auxiliary_output_window_count];
#else
layout(std430, binding = 3) buffer AuxiliaryOutputBuffer {
    VULFORMER_OUTPUT_SCALAR auxiliary_output_data[];
} auxiliary_output_buffers[1];
#endif
#endif

#endif // VULFORMER_FIXED_STORAGE_PRIMARY
#include "invocation_operand_arguments.glsl"

#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
#ifdef VULFORMER_INVOCATION_WINDOWS
#define VULFORMER_INPUT_AT(index) \
    input_windows[vulformer_invocation_pointer(0u).x].input_data[vulformer_invocation_pointer(0u).y + (index)]
#define VULFORMER_OUTPUT_AT(index) \
    output_windows[vulformer_invocation_pointer(1u).x].output_data[vulformer_invocation_pointer(1u).y + (index)]
#ifdef VULFORMER_INVOCATION_AUX_INPUT
#define VULFORMER_AUXILIARY_AT(index) \
    auxiliary_windows[vulformer_invocation_pointer(2u).x].auxiliary_data[vulformer_invocation_pointer(2u).y + (index)]
#endif
#ifdef VULFORMER_INVOCATION_AUX_OUTPUT
#define VULFORMER_AUXILIARY_OUTPUT_AT(index) \
    auxiliary_output_windows[vulformer_invocation_pointer(3u).x].auxiliary_output_data[vulformer_invocation_pointer(3u).y + (index)]
#endif
#else
#define VULFORMER_INPUT_AT(index) \
    input_buffers[vulformer_invocation_pointer(0u).x].input_data[vulformer_invocation_pointer(0u).y + (index)]
#define VULFORMER_OUTPUT_AT(index) \
    output_buffers[vulformer_invocation_pointer(1u).x].output_data[vulformer_invocation_pointer(1u).y + (index)]
#ifdef VULFORMER_INVOCATION_AUX_INPUT
#define VULFORMER_AUXILIARY_AT(index) \
    auxiliary_buffers[vulformer_invocation_pointer(2u).x].auxiliary_data[vulformer_invocation_pointer(2u).y + (index)]
#endif
#ifdef VULFORMER_INVOCATION_AUX_OUTPUT
#define VULFORMER_AUXILIARY_OUTPUT_AT(index) \
    auxiliary_output_buffers[vulformer_invocation_pointer(3u).x].auxiliary_output_data[vulformer_invocation_pointer(3u).y + (index)]
#endif
#endif

#endif // VULFORMER_FIXED_STORAGE_PRIMARY
#endif
