// A primary publishes the current bank pointer in its ordered root packet.
// The direct ABI remains specialized off; only the complete pointer is loaded
// once, with the current table origin, before any parameter/stride/status access.
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(constant_id = 12) const bool attention_indirect_parameters = false;
// The invocation owner retains this bank; the primary publishes its BDA in
// the existing ordered root cell, together with the selected row's table
// origin. A cached body retains neither the layer nor the member's location.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer AttentionParameterWords {
    uint words[];
};
uvec2 attention_parameter_pointer;
uint attention_parameter_stride_word;
#endif
uint attention_parameter_word(uint index);
uint attention_stride_word();
float current_attention_score_scale, current_attention_score_parameter;

void attention_initialize_parameters() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    attention_parameter_pointer = uvec2(params.key_offset, params.value_offset);
    attention_parameter_stride_word = params.value_page_stride;
    if (attention_indirect_parameters) {
        AttentionParameterWords root = AttentionParameterWords(attention_parameter_pointer);
        // The primary publishes the selected header and its relative table
        // origin together. Resolve both once, outside all attention loops.
        attention_parameter_pointer = uvec2(root.words[0], root.words[1]);
        attention_parameter_stride_word = root.words[2];
    }
#endif
    current_attention_score_scale = params.score_scale;
    current_attention_score_parameter = params.score_transform_parameter;
    if (params.key_page_stride == 0u) {
        uint stride_word = attention_stride_word();
        current_attention_score_scale =
            uintBitsToFloat(attention_parameter_word(stride_word + 24u));
        current_attention_score_parameter =
            uintBitsToFloat(attention_parameter_word(stride_word + 25u));
    }
}
// Direct callers retain their push ABI. Indirect recorded bodies use the
// current table origin, so a different layer/member does not change the body.
uint attention_stride_word() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return attention_parameter_stride_word;
#else
    return params.value_page_stride;
#endif
}
uint attention_status_word() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    if (attention_indirect_parameters)
        return attention_parameter_stride_word + 2u;
#endif
    return params.output_offset;
}
uint attention_parameter_word(uint index) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return AttentionParameterWords(attention_parameter_pointer).words[index];
#else
    return generation_parameters[index];
#endif
}

float attention_score_scale() { return current_attention_score_scale; }
float attention_score_parameter() { return current_attention_score_parameter; }

// The retained shaped bank carries current roots in each layer/member record.
// Direct four-word callers retain the original push-constant ABI.
uint attention_current_query_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + 3u)
        : params.query_offset;
#endif
}

uint attention_current_output_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + 4u)
        : params.output_offset;
#endif
}

uvec2 attention_current_query_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 14u),
                 attention_parameter_word(attention_stride_word() + 3u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + 14u)
                     : 0u,
                 attention_current_query_offset());
#endif
}

uvec2 attention_current_output_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 15u),
                 attention_parameter_word(attention_stride_word() + 4u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + 15u)
                     : 0u,
                 attention_current_output_offset());
#endif
}

uint attention_current_rotary_query_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u && params.rotary_key_dim != 0u
        ? attention_parameter_word(attention_stride_word() + 5u)
        : params.rotary_query_offset;
#endif
}

uvec2 attention_current_rotary_query_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 20u),
                 attention_parameter_word(attention_stride_word() + 5u));
#else
    return uvec2(params.key_page_stride == 0u && params.rotary_key_dim != 0u
                     ? attention_parameter_word(attention_stride_word() + 20u)
                     : 0u,
                 attention_current_rotary_query_offset());
#endif
}

#ifndef VULFORMER_SPLIT
uint attention_current_candidate_key_source_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + 6u)
        : params.candidate_key_source_offset;
#endif
}

uint attention_current_candidate_value_source_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + 7u)
        : params.candidate_value_source_offset;
#endif
}

uvec2 attention_current_candidate_key_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 16u),
                 attention_parameter_word(attention_stride_word() + 6u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + 16u)
                     : 0u,
                 attention_current_candidate_key_source_offset());
#endif
}

uvec2 attention_current_candidate_value_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 17u),
                 attention_parameter_word(attention_stride_word() + 7u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + 17u)
                     : 0u,
                 attention_current_candidate_value_source_offset());
#endif
}
#endif

uint attention_current_key_offset(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 8u) / 4u
        : params.key_offset;
#endif
}

uint attention_current_value_offset(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 9u) / 4u
        : params.value_offset;
#endif
}

uint attention_current_key_byte_offset(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 8u)
        : params.key_offset;
#endif
}

uint attention_current_value_byte_offset(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 9u)
        : params.value_offset;
#endif
}

uvec2 attention_current_key_pointer(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 18u),
                 attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 8u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 18u)
                     : member,
                 attention_current_key_byte_offset(member));
#endif
}

uvec2 attention_current_value_pointer(uint member) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 19u),
                 attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 9u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 19u)
                     : member,
                 attention_current_value_byte_offset(member));
#endif
}

uint attention_current_member_capacity(uint member, uint native_capacity) {
    return params.key_page_stride == 0u
        ? min(params.reserved_token_count,
              attention_parameter_word(attention_stride_word() + member * attention_layer_record_words + 10u))
        : native_capacity;
}

uint attention_current_split_statistics_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + 11u)
        : 0u;
#endif
}

uvec2 attention_current_split_statistics_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 22u),
                 attention_parameter_word(attention_stride_word() + 11u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + 22u)
                     : 0u,
                 attention_current_split_statistics_offset());
#endif
}

uint attention_current_split_final_offset(uint native_offset) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u
        ? attention_parameter_word(attention_stride_word() + 12u)
        : native_offset;
#endif
}

uvec2 attention_current_split_final_pointer(uint native_offset) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 23u),
                 attention_parameter_word(attention_stride_word() + 12u));
#else
    return uvec2(params.key_page_stride == 0u
                     ? attention_parameter_word(attention_stride_word() + 23u)
                     : 0u,
                 attention_current_split_final_offset(native_offset));
#endif
}

uint attention_current_sink_offset() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return 0u; // The current BDA already includes the view origin.
#else
    return params.key_page_stride == 0u && params.has_sink != 0u
        ? attention_parameter_word(attention_stride_word() + 13u)
        : params.sink_offset;
#endif
}

uvec2 attention_current_sink_pointer() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    return uvec2(attention_parameter_word(attention_stride_word() + 21u),
                 attention_parameter_word(attention_stride_word() + 13u));
#else
    return uvec2(params.key_page_stride == 0u && params.has_sink != 0u
                     ? attention_parameter_word(attention_stride_word() + 21u)
                     : 0u,
                 attention_current_sink_offset());
#endif
}
