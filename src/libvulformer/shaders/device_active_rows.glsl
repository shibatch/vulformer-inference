#ifdef VULFORMER_DEVICE_ACTIVE_ROWS
#ifndef VULFORMER_DEVICE_ACTIVE_ROW_BINDING
#error VULFORMER_DEVICE_ACTIVE_ROW_BINDING must name the appended count buffer
#endif

#if defined(VULFORMER_FIXED_STORAGE_PRIMARY)
// The selected count is another complete physical pointer in the same
// invocation frame. The sealed table supplies its backing once at startup.
#elif defined(VULFORMER_INVOCATION_OPERANDS)
layout(constant_id = 4) const uint device_active_window_count = 1u;
layout(set = 0, binding = VULFORMER_DEVICE_ACTIVE_ROW_BINDING, std430)
    readonly buffer DeviceActiveRowWindow {
    uint values[];
} device_active_row_windows[device_active_window_count];
#define device_active_row_buffer device_active_row_windows[vulformer_invocation_pointer(2u).x]
#else
layout(set = 0, binding = VULFORMER_DEVICE_ACTIVE_ROW_BINDING, std430)
    readonly buffer DeviceActiveRowBuffer {
    uint values[];
} device_active_row_buffer;
#endif

// The selected scalar is a current operand; row begin/capacity are fixed tile
// geometry. Native modules retain their descriptor-relative offset unchanged.
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY)
#define VULFORMER_DEVICE_COUNT_BASE 0u
#elif defined(VULFORMER_INVOCATION_OPERANDS)
#include "invocation_operand_arguments.glsl"
#define VULFORMER_DEVICE_COUNT_BASE vulformer_invocation_offset(2u)
#else
#define VULFORMER_DEVICE_COUNT_BASE 0u
#endif
uint vulformer_device_active_row_total() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    const uvec2 count = vulformer_invocation_pointer(2u);
    return vulformer_fixed_load_u32(count, push_constants.device_active_row_offset);
#else
    return device_active_row_buffer.values[
        VULFORMER_DEVICE_COUNT_BASE + push_constants.device_active_row_offset];
#endif
}

uint vulformer_device_active_rows() {
    uint total = vulformer_device_active_row_total();
    if (total > push_constants.device_active_row_capacity ||
        total <= push_constants.device_active_row_begin)
        return 0u;
    return min(total - push_constants.device_active_row_begin,
               push_constants.device_active_row_tile_capacity);
}

#undef VULFORMER_ACTIVE_ROWS
#undef VULFORMER_INVALID_ACTIVE_M
#define VULFORMER_ACTIVE_ROWS vulformer_device_active_rows()
#define VULFORMER_INVALID_ACTIVE_M (VULFORMER_ACTIVE_ROWS == 0u)
#endif
