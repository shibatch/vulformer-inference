// One grouped projection ABI shared by scalar, packed and INT16 consumers.
// The output column offset permits separate gate/up codecs to write one
// choice-major activation bank without a descriptor-alignment-dependent view.
#ifdef VULFORMER_GROUPED_EXPERT_ROWS
    uint grouped_route_offset;
    uint grouped_block_offset;
    uint grouped_scale_offset;
    uint grouped_bias_offset;
    uint grouped_choice_count;
    uint grouped_active_expert_count;
    uint grouped_expert_count;
    uint grouped_column_parts;
    uint grouped_block_range_bytes;
    uint grouped_scale_range_bytes;
    uint grouped_output_column_offset;
    uint grouped_input_offset;
    uint grouped_output_offset;
    uint grouped_map_offset;
#ifdef VULFORMER_FIXED_GROUPED
    uvec2 argument_address;
#endif
#endif
