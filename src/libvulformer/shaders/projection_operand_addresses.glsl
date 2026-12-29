#ifndef VULFORMER_PROJECTION_OPERAND_ADDRESSES
#define VULFORMER_PROJECTION_OPERAND_ADDRESSES

// Ordinary projection geometry supplies row/column positions. Only the two
// independent activation roots belong to the current invocation.
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 0
#define params push_constants
#include "invocation_operand_arguments.glsl"
#undef params
#ifdef VULFORMER_PROJECTION_ACTIVATION_BUFFERS
// Inactive physical-M lanes may still issue speculative BDA reads before the
// software driver's result mask. Preserve every valid affine index, but keep
// those unused reads inside the host-validated logical input extent. This is
// an ordinary floating view; converted words and grouped maps use their own
// coordinate authorities below/in grouped_expert_rows.glsl.
#define VULFORMER_INPUT_INDEX(index) min((index), \
    (push_constants.M - 1u) * push_constants.input_row_stride_elements + \
    push_constants.K - 1u)
#else
#define VULFORMER_INPUT_INDEX(index) (index)
#endif
#define VULFORMER_OUTPUT_INDEX(index) (index)
#elif defined(VULFORMER_INVOCATION_OPERANDS)
#include "invocation_operand_arguments.glsl"
#define VULFORMER_INPUT_INDEX(index) (vulformer_invocation_offset(0u) + (index))
#define VULFORMER_OUTPUT_INDEX(index) (vulformer_invocation_offset(1u) + (index))
#else
#define VULFORMER_INPUT_INDEX(index) (index)
#define VULFORMER_OUTPUT_INDEX(index) (index)
#endif

#ifdef VULFORMER_PROJECTION_VECTOR_INPUT
// The vector descriptor aliases the scalar input window. A root whose offset
// is not four-element aligned must reconstruct the same raw group from scalar
// components; truncating its offset would read a different input. Arithmetic
// precision and narrowing stay with the existing activation loader.
VULFORMER_INPUT_VEC4 vulformer_projection_input_vector(uint vector_index) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    const uint scalar = 4u * vector_index;
#if VULFORMER_INPUT_STORAGE == 2
    return u16vec4(
        uint16_t(vulformer_bfloat16_rne_bits(load_input_activation(scalar))),
        uint16_t(vulformer_bfloat16_rne_bits(load_input_activation(scalar + 1u))),
        uint16_t(vulformer_bfloat16_rne_bits(load_input_activation(scalar + 2u))),
        uint16_t(vulformer_bfloat16_rne_bits(load_input_activation(scalar + 3u))));
#else
    return VULFORMER_INPUT_VEC4(
        load_input_activation(scalar), load_input_activation(scalar + 1u),
        load_input_activation(scalar + 2u), load_input_activation(scalar + 3u));
#endif
#elif defined(VULFORMER_INVOCATION_OPERANDS)
    const uint scalar = VULFORMER_INPUT_INDEX(4u * vector_index);
    if ((scalar & 3u) != 0u)
        return VULFORMER_INPUT_VEC4(input_buffer.values[scalar],
            input_buffer.values[scalar + 1u], input_buffer.values[scalar + 2u],
            input_buffer.values[scalar + 3u]);
    return vector_input_buffer.values[scalar / 4u];
#else
    return vector_input_buffer.values[vector_index];
#endif
}
#endif
#endif
