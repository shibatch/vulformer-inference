// Shared ordinary and absorbed-MLA page operands. Ordinary encoded variants
// read block payloads; summaries and attention arithmetic remain Float32.
// Query storage follows the selected activation representation.
#include "activation_storage.glsl"

layout(push_constant) uniform PushConstants {
    uint key_dim;
    uint value_dim;
    uint token_count;
    uint score_transform;
    float score_scale;
    float score_transform_parameter;
    uint query_offset;
    uint key_offset;
    uint value_offset;
    uint key_row_stride;
    uint value_row_stride;
    uint summary_offset;
    uint query_head_count;
    uint kv_head_count;
    uint tasks_per_head;
    uint rotary_key_dim;
    uint rotary_query_offset;
    uint summary_row_stride;
#if defined(VULFORMER_ENCODED_KV) || defined(VULFORMER_FIXED_STORAGE_PRIMARY)
    uint kv_format; // 1: Q8_32_F32, 2: Q10_32_F32, 4: Q4_16_F16
#endif
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    uint address_alignment_padding;
    uvec2 query_address;
    uvec2 key_address;
    uvec2 value_address;
    uvec2 summary_address;
    uvec2 rotary_address;
#endif
} params;

float summary_score_scale, summary_score_parameter;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_fp32.glsl"
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 0
#define VULFORMER_INVOCATION_ARGUMENT_ADDRESS params.query_address
#include "invocation_operand_arguments.glsl"
#include "paged_attention_summary_visibility.glsl"
layout(constant_id = 11) const bool current_summary_roots = false;
uvec2 summary_query_root, summary_key_root, summary_value_root;
uvec2 summary_root, summary_rotary_root;
// One load phase resolves current complete pointers. Tile-relative offsets
// retain the existing scalar/fused arithmetic and dispatch topology.
void initialize_summary_roots() {
    vulformer_initialize_invocation_frame();
    summary_query_root = params.query_address;
    summary_key_root = params.key_address;
    summary_value_root = params.value_address;
    summary_root = params.summary_address;
    summary_rotary_root = params.rotary_address;
    summary_score_scale = params.score_scale;
    summary_score_parameter = params.score_transform_parameter;
    if (current_summary_roots) {
        uvec2 frame = vulformer_invocation_frame_address();
        summary_score_scale = vulformer_fixed_load_f32(frame, 19u);
        summary_score_parameter = vulformer_fixed_load_f32(frame, 20u);
        summary_root = vulformer_invocation_pointer(0u);
        summary_query_root = vulformer_invocation_pointer(3u);
        summary_rotary_root = vulformer_invocation_pointer(4u);
        summary_key_root = vulformer_address_offset(vulformer_invocation_pointer(5u), params.key_address.y * 4u);
        summary_value_root = vulformer_address_offset(vulformer_invocation_pointer(6u), params.value_address.y * 4u);
    }
}

float vulformer_fixed_load_query(uvec2 address, uint element) {
#if VULFORMER_INPUT_STORAGE == 0
    return vulformer_fixed_load_f32(address, element);
#else
    uint bits = vulformer_fixed_load_u16(address, element);
#if VULFORMER_INPUT_STORAGE == 1
    return unpackHalf2x16(bits).x;
#else
    return uintBitsToFloat(bits << 16u);
#endif
#endif
}
#define QUERY_AT(offset) vulformer_fixed_load_query(summary_query_root, offset)
#define ROTARY_AT(offset) vulformer_fixed_load_query(summary_rotary_root, offset)
#ifdef VULFORMER_ENCODED_KV
#define VULFORMER_SUMMARY_CURRENT_ROOTS 1
#include "paged_kv_block_read.glsl"
#define KEY_AT(offset) kv_key_at(offset)
#define VALUE_AT(offset) kv_value_at(offset)
#else
#define KEY_AT(offset) vulformer_fixed_load_f32(summary_key_root, offset)
#define VALUE_AT(offset) vulformer_fixed_load_f32(summary_value_root, offset)
#endif
#define SUMMARY_AT(offset) vulformer_fixed_load_f32(summary_root, offset)
#define SUMMARY_SET(offset, value) vulformer_fixed_store_f32(summary_root, offset, value)
#else
layout(std430, binding = 0) readonly buffer QueryBuffer { VULFORMER_INPUT_SCALAR query[]; };
#ifdef VULFORMER_ENCODED_KV
layout(std430, binding = 1) readonly buffer KeysBuffer { uint keys[]; };
layout(std430, binding = 2) readonly buffer ValuesBuffer { uint values[]; };
layout(std430, binding = 3) buffer SummaryBuffer { float summary[]; };
#include "paged_kv_block_read.glsl"
#define KEY_AT(offset) kv_key_at(offset)
#define VALUE_AT(offset) kv_value_at(offset)
#else
layout(std430, binding = 1) readonly buffer KeysBuffer { float keys[]; };
layout(std430, binding = 2) readonly buffer ValuesBuffer { float values[]; };
layout(std430, binding = 3) buffer SummaryBuffer { float summary[]; };
#define KEY_AT(offset) keys[offset]
#define VALUE_AT(offset) values[offset]
#endif

layout(std430, binding = 4) readonly buffer RotaryQueryBuffer { VULFORMER_INPUT_SCALAR rotary_query[]; };
#define QUERY_AT(offset) vulformer_load_activation(query[offset])
#define ROTARY_AT(offset) vulformer_load_activation(rotary_query[offset])
#define SUMMARY_AT(offset) summary[offset]
#define SUMMARY_SET(offset, value) summary[offset] = value
void initialize_summary_roots() {
    summary_score_scale = params.score_scale;
    summary_score_parameter = params.score_transform_parameter;
}
#endif
