// Matches CompiledAttentionParameterLayout in the host workspace plan.
const uint attention_layer_record_words = 26u;
// Shared compiled-decode push ABI for scalar and matrix consumers.
layout(push_constant) uniform PushConstants {
    uint key_dim;
    uint value_dim;
    uint reserved_token_count;
    uint sliding_window;
    uint tokens_per_page;
    uint score_transform;
    float score_scale;
    float score_transform_parameter;
    uint query_offset;
    uint key_offset;
    uint value_offset;
    uint key_row_stride;
    uint value_row_stride;
    uint key_page_stride;
    uint value_page_stride;
    uint output_offset;
    uint sink_offset;
    uint has_sink;
    uint query_head_count;
    uint kv_head_count;
    uint member_count;
    uint query_member_stride;
    uint output_member_stride;
    uint candidate_key_member_stride;
    uint candidate_value_member_stride;
    uint rotary_key_dim;
    uint rotary_query_offset;
    uint rotary_query_member_stride;
#ifdef VULFORMER_SPLIT
    uint split_count;
    uint split_final_output_offset;
#else
    uint candidate_key_source_offset;
    uint candidate_value_source_offset;
#endif
    uint query_rows;
    uint parameter_offset;
} params;
