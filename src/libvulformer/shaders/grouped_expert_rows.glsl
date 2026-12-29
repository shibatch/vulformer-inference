#ifdef VULFORMER_GROUPED_EXPERT_ROWS
#ifndef VULFORMER_GROUPED_ROUTE_BINDING
#error VULFORMER_GROUPED_ROUTE_BINDING must name the grouped route buffer
#endif
#ifndef VULFORMER_GROUPED_OFFSET_BINDING
#error VULFORMER_GROUPED_OFFSET_BINDING must name the grouped offset buffer
#endif

// Scalar invocation ABI keeps the native buffer bindings and appends its
// address bank. Actual extents/source grants are validated by the host owner.
#ifdef VULFORMER_FIXED_GROUPED
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 0
#ifndef params
#define params push_constants
#define VULFORMER_GROUPED_UNDEF_PARAMS
#endif
#include "invocation_operand_arguments.glsl"
#ifdef VULFORMER_GROUPED_UNDEF_PARAMS
#undef params
#undef VULFORMER_GROUPED_UNDEF_PARAMS
#endif
#define VULFORMER_GROUPED_INPUT_OFFSET 0u
#define VULFORMER_GROUPED_OUTPUT_OFFSET 0u
#define VULFORMER_GROUPED_ROUTE_OFFSET 0u
#define VULFORMER_GROUPED_MAP_OFFSET 0u
#elif defined(VULFORMER_INVOCATION_OPERANDS)
#ifdef VULFORMER_GROUPED_MAP_BINDING
#define VULFORMER_INVOCATION_ARGUMENT_BINDING (VULFORMER_GROUPED_MAP_BINDING + 1)
#else
#define VULFORMER_INVOCATION_ARGUMENT_BINDING (VULFORMER_GROUPED_OFFSET_BINDING + 1)
#endif
#include "invocation_operand_arguments.glsl"
#define VULFORMER_GROUPED_INPUT_OFFSET vulformer_invocation_offset(0u)
#define VULFORMER_GROUPED_OUTPUT_OFFSET vulformer_invocation_offset(1u)
#define VULFORMER_GROUPED_ROUTE_OFFSET vulformer_invocation_offset(2u)
#define VULFORMER_GROUPED_MAP_OFFSET vulformer_invocation_offset(3u)
#else
#define VULFORMER_GROUPED_INPUT_OFFSET push_constants.grouped_input_offset
#define VULFORMER_GROUPED_OUTPUT_OFFSET push_constants.grouped_output_offset
#define VULFORMER_GROUPED_ROUTE_OFFSET push_constants.grouped_route_offset
#define VULFORMER_GROUPED_MAP_OFFSET push_constants.grouped_map_offset
#endif

#ifdef VULFORMER_FIXED_GROUPED
#elif defined(VULFORMER_INVOCATION_OPERANDS)
layout(constant_id = 2) const uint grouped_route_window_count = 1u;
layout(set = 0, binding = VULFORMER_GROUPED_ROUTE_BINDING, std430)
    readonly buffer GroupedExpertRouteWindow {
    uint values[];
} grouped_route_windows[grouped_route_window_count];
#define grouped_expert_route_buffer grouped_route_windows[vulformer_invocation_pointer(2u).x]
#else
layout(set = 0, binding = VULFORMER_GROUPED_ROUTE_BINDING, std430)
    readonly buffer GroupedExpertRouteBuffer {
    uint values[];
} grouped_expert_route_buffer;
#endif
#ifndef VULFORMER_FIXED_GROUPED
layout(set = 0, binding = VULFORMER_GROUPED_OFFSET_BINDING, std430)
    readonly buffer GroupedExpertOffsetBuffer {
    uint values[];
} grouped_expert_offset_buffer;
#endif

uint vulformer_grouped_route_value(uint choice) {
#ifdef VULFORMER_FIXED_GROUPED
    uvec2 address = vulformer_invocation_pointer(2u);
    return vulformer_fixed_load_u32(address, choice);
#else
    return grouped_expert_route_buffer.values[VULFORMER_GROUPED_ROUTE_OFFSET + choice];
#endif
}
uint vulformer_grouped_offset_value(uint index) {
#ifdef VULFORMER_FIXED_GROUPED
    uvec2 address = vulformer_invocation_pointer(7u);
    return vulformer_fixed_load_u32(address, index);
#else
    return grouped_expert_offset_buffer.values[index];
#endif
}

#ifdef VULFORMER_GROUPED_MAP_BINDING
#ifdef VULFORMER_FIXED_GROUPED
#elif defined(VULFORMER_INVOCATION_OPERANDS)
layout(constant_id = 3) const uint grouped_map_window_count = 1u;
layout(set = 0, binding = VULFORMER_GROUPED_MAP_BINDING, std430)
    readonly buffer GroupedExpertMapWindow {
    uint words[];
} grouped_map_windows[grouped_map_window_count];
#define grouped_expert_map grouped_map_windows[vulformer_invocation_pointer(3u).x]
#else
layout(set = 0, binding = VULFORMER_GROUPED_MAP_BINDING, std430)
    readonly buffer GroupedExpertMapBuffer { uint words[]; } grouped_expert_map;
#endif
uint vulformer_grouped_rows() {
#ifdef VULFORMER_FIXED_GROUPED
    uvec2 address = vulformer_invocation_pointer(3u);
    return vulformer_fixed_load_u32(address, gl_GlobalInvocationID.y * 9u);
#else
    return grouped_expert_map.words[VULFORMER_GROUPED_MAP_OFFSET + gl_GlobalInvocationID.y * 9u];
#endif
}
uint vulformer_grouped_mapped_choice(uint row) {
#ifdef VULFORMER_FIXED_GROUPED
    uvec2 address = vulformer_invocation_pointer(3u);
    return vulformer_fixed_load_u32(address, gl_GlobalInvocationID.y * 9u + 1u + row);
#else
    return grouped_expert_map.words[VULFORMER_GROUPED_MAP_OFFSET + gl_GlobalInvocationID.y * 9u + 1u + row];
#endif
}
#define VULFORMER_GROUPED_M 8u
#else
#define VULFORMER_GROUPED_M 1u
#endif

uint vulformer_grouped_choice() {
    return gl_GlobalInvocationID.y;
}

uint vulformer_grouped_expert() {
    return vulformer_grouped_route_value(vulformer_grouped_choice());
}

bool vulformer_grouped_invalid() {
    return push_constants.M != VULFORMER_GROUPED_M ||
        push_constants.grouped_active_expert_count == 0u ||
        vulformer_grouped_choice() >= push_constants.grouped_choice_count ||
        vulformer_grouped_expert() >= push_constants.grouped_expert_count
#ifdef VULFORMER_GROUPED_MAP_BINDING
        || vulformer_grouped_rows() == 0u || vulformer_grouped_rows() > 8u
#endif
        ;
}

uint vulformer_grouped_input_index(uint local_index) {
#ifdef VULFORMER_GROUPED_MAP_BINDING
    const uint choice = vulformer_grouped_mapped_choice(
        local_index / push_constants.input_row_stride_elements);
    local_index %= push_constants.input_row_stride_elements;
#else
    const uint choice = vulformer_grouped_choice();
#endif
    const uint source_row = choice / push_constants.grouped_active_expert_count;
    return VULFORMER_GROUPED_INPUT_OFFSET + source_row * push_constants.input_row_stride_elements + local_index;
}

uint vulformer_grouped_output_index(uint local_index) {
#ifdef VULFORMER_GROUPED_MAP_BINDING
    const uint choice = vulformer_grouped_mapped_choice(
        local_index / push_constants.output_row_stride_elements);
    local_index %= push_constants.output_row_stride_elements;
#else
    const uint choice = vulformer_grouped_choice();
#endif
    return VULFORMER_GROUPED_OUTPUT_OFFSET + choice * push_constants.output_row_stride_elements +
        push_constants.grouped_output_column_offset + local_index;
}

// Column-concatenated matrices share the same decoder and reduction. Only the
// immutable source address changes; each part is a complete equal-width matrix.
uint vulformer_grouped_block_offset(uint offset) {
    if (push_constants.grouped_column_parts == 1u)
        return vulformer_grouped_offset_value(
            push_constants.grouped_block_offset + vulformer_grouped_expert()) + offset;
    const uint bytes = push_constants.logical_weight_bytes / push_constants.grouped_column_parts;
    // Two-column tiles form the unused final-column address before checking
    // its tail. Keep that address in the last part, without reading another
    // expert's offset entry. No consumer loads the excluded column.
    const uint part = min(offset / bytes, push_constants.grouped_column_parts - 1u);
    return vulformer_grouped_offset_value(
        push_constants.grouped_block_offset +
        vulformer_grouped_expert() * push_constants.grouped_column_parts + part) + offset - part * bytes;
}

uint vulformer_grouped_scale_offset(uint offset) {
    if (push_constants.grouped_column_parts == 1u)
        return vulformer_grouped_offset_value(
            push_constants.grouped_scale_offset + vulformer_grouped_expert()) + offset;
    const uint bytes = push_constants.logical_scale_bytes / push_constants.grouped_column_parts;
    const uint part = min(offset / bytes, push_constants.grouped_column_parts - 1u);
    return vulformer_grouped_offset_value(
        push_constants.grouped_scale_offset +
        vulformer_grouped_expert() * push_constants.grouped_column_parts + part) + offset - part * bytes;
}

uint vulformer_grouped_bias_index(uint local_index) {
    if (push_constants.grouped_column_parts == 1u)
        return (vulformer_grouped_offset_value(
            push_constants.grouped_bias_offset + vulformer_grouped_expert()) >> 2u) + local_index;
    const uint width = push_constants.N / push_constants.grouped_column_parts;
    const uint byte_offset = vulformer_grouped_offset_value(
        push_constants.grouped_bias_offset +
        vulformer_grouped_expert() * push_constants.grouped_column_parts + local_index / width);
    return (byte_offset >> 2u) + local_index % width;
}

// Individual matrix extents and equal partitions are validated at preparation.
// Concatenation may span disjoint subranges of the same descriptor; the guard
// therefore uses its exact retained span. Ordinary atlases retain their original
// per-expert logical bound.
uint vulformer_grouped_block_limit() {
    if (push_constants.grouped_column_parts == 1u)
        return vulformer_grouped_block_offset(0u) + push_constants.logical_weight_bytes;
    return push_constants.grouped_block_range_bytes;
}
uint vulformer_grouped_scale_limit() {
    if (push_constants.grouped_column_parts == 1u)
        return vulformer_grouped_scale_offset(0u) + push_constants.logical_scale_bytes;
    return push_constants.grouped_scale_range_bytes;
}

#undef VULFORMER_ACTIVE_ROWS
#undef VULFORMER_INVALID_ACTIVE_M
#ifdef VULFORMER_GROUPED_MAP_BINDING
#define VULFORMER_ACTIVE_ROWS vulformer_grouped_rows()
#else
#define VULFORMER_ACTIVE_ROWS 1u
#endif
#define VULFORMER_INVALID_ACTIVE_M vulformer_grouped_invalid()
#define VULFORMER_INPUT_INDEX(index) vulformer_grouped_input_index(index)
#define VULFORMER_OUTPUT_INDEX(index) vulformer_grouped_output_index(index)
#define VULFORMER_BLOCK_OFFSET(offset) \
    vulformer_grouped_block_offset(offset)
#define VULFORMER_BLOCK_LIMIT(bytes) \
    vulformer_grouped_block_limit()
#define VULFORMER_SCALE_OFFSET(offset) \
    vulformer_grouped_scale_offset(offset)
#define VULFORMER_SCALE_LIMIT(bytes) \
    vulformer_grouped_scale_limit()
#define VULFORMER_BIAS_INDEX(index) vulformer_grouped_bias_index(index)
#else
#include "projection_operand_addresses.glsl"
#define VULFORMER_BLOCK_OFFSET(offset) (offset)
#define VULFORMER_BLOCK_LIMIT(bytes) (bytes)
#define VULFORMER_SCALE_OFFSET(offset) (offset)
#define VULFORMER_SCALE_LIMIT(bytes) (bytes)
#define VULFORMER_BIAS_INDEX(index) (index)
#endif
