#include "activation_storage.glsl"
#ifdef VULFORMER_ENCODED_KV
#include "paged_kv_block_codec.glsl"
#endif

// Canonical retained-attention ABI and operand addressing for both numerical
// modes and their candidate writer. This is not a second softmax or KV owner.
#include "paged_attention_compiled_decode_push.glsl"

#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_activation.glsl"
// The shared root accessor uses the key/value push words as one BDA,
// either to the parameter bank or to its ordered pointer cell.
#else
layout(std430, binding = 0) readonly buffer QueryBuffer { VULFORMER_INPUT_SCALAR query[]; }
    query_buffers[1];
#ifdef VULFORMER_ENCODED_KV
layout(std430, binding = 1) buffer KeysBuffer { uint keys[]; }
    key_buffers[32];
layout(std430, binding = 2) buffer ValuesBuffer { uint values[]; }
    value_buffers[32];
#else
layout(std430, binding = 1) buffer KeysBuffer { float keys[]; }
    key_buffers[32];
layout(std430, binding = 2) buffer ValuesBuffer { float values[]; }
    value_buffers[32];
#endif
layout(std430, binding = 3) buffer OutputBuffer { float output_vec[]; }
    output_buffers[1];
layout(std430, binding = 4) readonly buffer SinkBuffer { float sinks[]; }
    sink_buffers[1];
layout(std430, binding = 5) buffer ParameterBuffer {
    uint generation_parameters[];
};
#ifdef VULFORMER_SPLIT
layout(std430, binding = 6) buffer SplitStatistics {
    float split_statistics[];
} split_statistics_buffers[1];
layout(std430, binding = 7) writeonly buffer SplitFinalOutput {
    float final_output[];
} split_final_buffers[1];
#else
layout(std430, binding = 6) readonly buffer CandidateKeyBuffer {
    VULFORMER_INPUT_SCALAR candidate_keys[];
} candidate_key_buffers[1];
layout(std430, binding = 7) readonly buffer CandidateValueBuffer {
    VULFORMER_INPUT_SCALAR candidate_values[];
} candidate_value_buffers[1];
#endif

layout(std430, binding = 8) readonly buffer RotaryQueryBuffer {
    VULFORMER_INPUT_SCALAR rotary_query[];
} rotary_query_buffers[1];
#endif
#include "paged_attention_compiled_current_roots.glsl"
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && defined(VULFORMER_COHORT_FP32_CACHED_ROOTS)
uint attention_key_stride(uint member);
uint attention_value_stride(uint member);
uvec2 cached_query_pointer;
uvec2 cached_key_pointer;
uvec2 cached_value_pointer;
uvec2 cached_output_pointer;
uvec2 cached_sink_pointer;
uint cached_key_offset;
uint cached_value_offset;
uint cached_key_stride;
uint cached_value_stride;
void attention_cache_roots(uint member) {
    cached_query_pointer = attention_current_query_pointer();
    cached_key_pointer = attention_current_key_pointer(member);
    cached_value_pointer = attention_current_value_pointer(member);
    cached_output_pointer = attention_current_output_pointer();
#ifndef VULFORMER_ATTENTION_NO_SINK
    cached_sink_pointer = attention_current_sink_pointer();
#endif
    cached_key_offset = attention_current_key_offset(member);
    cached_value_offset = attention_current_value_offset(member);
    cached_key_stride = attention_key_stride(member);
    cached_value_stride = attention_value_stride(member);
}
#define ATTENTION_QUERY_POINTER cached_query_pointer
#define ATTENTION_KEY_POINTER(member) cached_key_pointer
#define ATTENTION_VALUE_POINTER(member) cached_value_pointer
#define ATTENTION_OUTPUT_POINTER cached_output_pointer
#define ATTENTION_SINK_POINTER cached_sink_pointer
#else
#define ATTENTION_QUERY_POINTER attention_current_query_pointer()
#define ATTENTION_KEY_POINTER(member) attention_current_key_pointer(member)
#define ATTENTION_VALUE_POINTER(member) attention_current_value_pointer(member)
#define ATTENTION_OUTPUT_POINTER attention_current_output_pointer()
#define ATTENTION_SINK_POINTER attention_current_sink_pointer()
#endif
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
float attention_query_value(uint index) {
    return vulformer_fixed_load_activation(
        ATTENTION_QUERY_POINTER, index);
}
float attention_rotary_query_value(uint index) {
    return vulformer_fixed_load_activation(
        attention_current_rotary_query_pointer(), index);
}
float attention_key_value(uint member, uint index) {
    return uintBitsToFloat(
        vulformer_fixed_load_u32(ATTENTION_KEY_POINTER(member), index));
}
uint attention_key_word(uint member, uint index) {
    return vulformer_fixed_load_u32(ATTENTION_KEY_POINTER(member), index);
}
uint attention_value_word(uint member, uint index) {
    return vulformer_fixed_load_u32(ATTENTION_VALUE_POINTER(member), index);
}
void attention_store_key_word(uint member, uint index, uint value) {
    vulformer_fixed_store_u32(attention_current_key_pointer(member), index, value);
}
void attention_store_value_word(uint member, uint index, uint value) {
    vulformer_fixed_store_u32(attention_current_value_pointer(member), index, value);
}
float attention_value_value(uint member, uint index) {
    return uintBitsToFloat(
        vulformer_fixed_load_u32(ATTENTION_VALUE_POINTER(member), index));
}
float attention_sink_value(uint index) {
    return vulformer_fixed_load_f32(
        ATTENTION_SINK_POINTER, index);
}
float attention_output_value(uint index) {
    return vulformer_fixed_load_f32(
        ATTENTION_OUTPUT_POINTER, index);
}
void attention_store_output(uint index, float value) {
    vulformer_fixed_store_f32(
        ATTENTION_OUTPUT_POINTER, index, value);
}
#ifndef VULFORMER_SPLIT
float attention_candidate_key_value(uint index) {
    return vulformer_fixed_load_activation(
        attention_current_candidate_key_pointer(), index);
}
float attention_candidate_value_value(uint index) {
    return vulformer_fixed_load_activation(
        attention_current_candidate_value_pointer(), index);
}
void attention_store_key(uint member, uint index, float value) {
    vulformer_fixed_store_f32(
        attention_current_key_pointer(member), index, value);
}
void attention_store_value(uint member, uint index, float value) {
    vulformer_fixed_store_f32(
        attention_current_value_pointer(member), index, value);
}
#else
float attention_split_statistic(uint index) {
    return vulformer_fixed_load_f32(
        attention_current_split_statistics_pointer(), index);
}
void attention_store_split_statistic(uint index, float value) {
    vulformer_fixed_store_f32(
        attention_current_split_statistics_pointer(), index, value);
}
#endif
#else
#define query query_buffers[attention_current_query_pointer().x].query
#define output_vec output_buffers[attention_current_output_pointer().x].output_vec
#define sinks sink_buffers[attention_current_sink_pointer().x].sinks
#define rotary_query rotary_query_buffers[attention_current_rotary_query_pointer().x].rotary_query
#ifdef VULFORMER_SPLIT
#define split_statistics split_statistics_buffers[attention_current_split_statistics_pointer().x].split_statistics
#define final_output split_final_buffers[attention_current_split_final_pointer(params.split_final_output_offset).x].final_output
#endif
#ifndef VULFORMER_SPLIT
#define candidate_keys candidate_key_buffers[attention_current_candidate_key_pointer().x].candidate_keys
#define candidate_values candidate_value_buffers[attention_current_candidate_value_pointer().x].candidate_values
#endif
#define attention_query_value(index) vulformer_load_activation(query[index])
#define attention_rotary_query_value(index) vulformer_load_activation(rotary_query[index])
#define attention_key_value(member, index) key_buffers[attention_current_key_pointer(member).x].keys[index]
#define attention_value_value(member, index) value_buffers[attention_current_value_pointer(member).x].values[index]
#define attention_key_word(member, index) key_buffers[attention_current_key_pointer(member).x].keys[index]
#define attention_value_word(member, index) value_buffers[attention_current_value_pointer(member).x].values[index]
#define attention_store_key_word(member, index, value) key_buffers[attention_current_key_pointer(member).x].keys[index] = (value)
#define attention_store_value_word(member, index, value) value_buffers[attention_current_value_pointer(member).x].values[index] = (value)
#define attention_sink_value(index) sinks[index]
#define attention_output_value(index) output_vec[index]
#define attention_store_output(index, value) output_vec[index] = (value)
#define attention_candidate_key_value(index) vulformer_load_activation(candidate_keys[index])
#define attention_candidate_value_value(index) vulformer_load_activation(candidate_values[index])
#define attention_store_key(member, index, value) key_buffers[attention_current_key_pointer(member).x].keys[index] = (value)
#define attention_store_value(member, index, value) value_buffers[attention_current_value_pointer(member).x].values[index] = (value)
#ifdef VULFORMER_SPLIT
#define attention_split_statistic(index) split_statistics[index]
#define attention_store_split_statistic(index, value) split_statistics[index] = (value)
#endif
#endif

// Shaped parameter banks keep nonfinite status in the per-layer tail, so
// header word3 carries each member's query count. Zero preserves older shaped
// witnesses; legacy four-word banks still use word3 as status. The maximum
// dispatch shape stays in the push ABI, but packed operands use useful rows.
uint attention_query_rows(uint member) {
    if (params.key_page_stride != 0u)
        return params.query_rows;
    uint rows = attention_parameter_word(params.parameter_offset + member * 4u + 3u);
    return rows != 0u ? rows : params.query_rows;
}

uint attention_member_offset(uint member, uint maximum_member_stride) {
    if (params.query_rows == 1u || params.key_page_stride != 0u)
        return member * maximum_member_stride;
    uint begin = 0u;
    for (uint prior = 0u; prior < member; ++prior)
        begin += attention_query_rows(prior);
    return begin * (maximum_member_stride / params.query_rows);
}

// A zero shared key stride selects per-member static layout metadata in the
// initialized parameter backing. This represents regular intervals, not an
// arbitrary fragmented page table. Candidate writes and both modes share it.
uint attention_key_stride(uint member) {
    return params.key_page_stride != 0 ? params.key_page_stride :
        attention_parameter_word(attention_stride_word() + member * attention_layer_record_words);
}
uint attention_value_stride(uint member) {
    return params.key_page_stride != 0 ? params.value_page_stride :
        attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 1u);
}

// Each member has its own descriptor extent even though the cohort shares
// one push constant. The final page omits alignment padding, hence ceiling
// division by the page stride. Host formation verifies full page payloads.
uint attention_reserved_tokens(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return attention_current_member_capacity(member, params.reserved_token_count);
#else
    uint key_pages = (uint(key_buffers[attention_current_key_pointer(member).x].keys.length()) - 1) /
                     attention_key_stride(member) + 1;
    uint value_pages = (uint(value_buffers[attention_current_value_pointer(member).x].values.length()) - 1) /
                       attention_value_stride(member) + 1;
    return attention_current_member_capacity(
        member, min(params.reserved_token_count,
                    min(key_pages, value_pages) * params.tokens_per_page));
#endif
}

// The compiled modes share operand addressing; only their existing reduction
// order differs. Ordinary values live in V, compact latent values live in K.
uint attention_key_address(uint member, uint page, uint page_token, uint kv_head) {
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && defined(VULFORMER_COHORT_FP32_CACHED_ROOTS)
    return cached_key_offset +
           page * cached_key_stride +
#else
    return attention_current_key_offset(member) +
           page * attention_key_stride(member) +
#endif
           page_token * params.key_row_stride + kv_head * params.key_dim;
}

uint attention_value_address(uint member, uint page, uint page_token, uint kv_head) {
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && defined(VULFORMER_COHORT_FP32_CACHED_ROOTS)
    return cached_value_offset +
           page * cached_value_stride +
#else
    return attention_current_value_offset(member) +
           page * attention_value_stride(member) +
#endif
           page_token * params.value_row_stride +
           kv_head * (params.value_row_stride / params.kv_head_count);
}

#ifdef VULFORMER_ENCODED_KV
// Ordinary encoded attention has no rotary query; compact MLA has no sinks.
// Reuse the respective unused push word for the K1 format without exceeding
// Vulkan's 128-byte minimum push-constant capacity.
uint attention_kv_format() {
#ifdef VULFORMER_STATIC_KV_FORMAT
    return VULFORMER_STATIC_KV_FORMAT;
#else
    return params.rotary_key_dim != 0u ? params.sink_offset
                                       : params.rotary_query_offset;
#endif
}
uint attention_encoded_word(uint member, uint page, uint page_token,
                            uint kv_head, uint channel, bool key) {
    uint dim = key ? params.key_dim : params.value_dim;
    uint blocks_per_head = (dim + 31u) / 32u;
    uint payload_words = kv_block_payload_words(attention_kv_format());
    uint base = key ? attention_key_address(member, page, page_token, 0u)
                    : attention_value_address(member, page, page_token, 0u);
    return base + (kv_head * blocks_per_head + channel / 32u) * payload_words;
}

float attention_encoded_value(uint member, uint page, uint page_token,
                              uint kv_head, uint channel, bool key) {
    uint block = attention_encoded_word(member, page, page_token,
                                        kv_head, channel, key);
    uint format = attention_kv_format();
    uint lane = channel % 32u;
    block += kv_block_group_word(format, lane);
    lane = kv_block_group_lane(format, lane);
    uint width = kv_block_code_width(format);
    uint bit = lane * width;
    uint word = block + KV_BLOCK_HEADER_WORDS + bit / 32u;
    uint high = bit % 32u + width > 32u
                    ? (key ? attention_key_word(member, word + 1u)
                           : attention_value_word(member, word + 1u)) : 0u;
    return kv_block_value(key ? attention_key_word(member, block)
                              : attention_value_word(member, block),
                          key ? attention_key_word(member, word)
                              : attention_value_word(member, word),
                          high, lane, format);
}
#endif

float attention_score_product(uint member, uint query_offset, uint head, uint row,
                              uint page, uint page_token, uint kv_head, uint d) {
    if (d < params.key_dim) {
        uint key = attention_key_address(member, page, page_token, kv_head);
#ifdef VULFORMER_ENCODED_KV
        return attention_query_value(query_offset + d) *
               attention_encoded_value(member, page, page_token,
                                       kv_head, d, true);
#else
        return attention_query_value(query_offset + d) *
               attention_key_value(member, key + d);
#endif
    }
    uint rotary_d = d - params.key_dim;
    uint rotary_offset = attention_current_rotary_query_offset() +
        attention_member_offset(member, params.rotary_query_member_stride) +
        (row * params.query_head_count + head) * params.rotary_key_dim;
    uint value = attention_value_address(member, page, page_token, kv_head);
    return attention_rotary_query_value(rotary_offset + rotary_d) *
#ifdef VULFORMER_ENCODED_KV
           uintBitsToFloat(attention_value_word(member, value + rotary_d));
#else
           attention_value_value(member, value + rotary_d);
#endif
}

float attention_value(uint member, uint page, uint page_token,
                      uint kv_head, uint d) {
    if (params.rotary_key_dim != 0) {
#ifdef VULFORMER_ENCODED_KV
        return attention_encoded_value(member, page, page_token, kv_head, d, true);
#else
        return attention_key_value(
            member, attention_key_address(member, page, page_token, kv_head) + d);
#endif
    }
#ifdef VULFORMER_ENCODED_KV
    return attention_encoded_value(member, page, page_token, kv_head, d, false);
#else
    return attention_value_value(
        member, attention_value_address(member, page, page_token, kv_head) + d);
#endif
}
