// Current visibility for one recorded page-local tile. The host preserves the
// planner's tile ordinal, page capacity and query row; no absent KV is read for
// an empty intersection. The bounded header follows eight complete pointers.
uvec2 vulformer_summary_visible_tokens(uint page_tokens, uint relative_page,
                                      uint query_row, uint tile_ordinal,
                                      uint tile_capacity) {
    uvec2 frame = vulformer_indirect_argument_bank
        ? vulformer_current_argument_bank : VULFORMER_INVOCATION_ARGUMENT_ADDRESS;
    uint candidate_begin = vulformer_fixed_load_u32(frame, 16u);
    uint window = vulformer_fixed_load_u32(frame, 17u);
    uint first_page = vulformer_fixed_load_u32(frame, 18u);
    uint end = candidate_begin + query_row + 1u;
    uint begin = window == 0u || end <= window ? 0u : end - window;
    uint page_begin = first_page + relative_page * page_tokens;
    uint tile_begin = max(begin, page_begin) + tile_ordinal * tile_capacity;
    uint tile_end = min(min(end, page_begin + page_tokens),
                        tile_begin + tile_capacity);
    return uvec2(tile_begin - page_begin,
                 tile_end > tile_begin ? tile_end - tile_begin : 0u);
}

// The enclosing published K/V planes have no gaps at logical page boundaries.
// All rows index from the first visible physical reference in the frame.
uvec2 vulformer_summary_dense_tile(uint row, uint ordinal, uint tile_capacity) {
    uvec2 frame = vulformer_indirect_argument_bank
        ? vulformer_current_argument_bank : VULFORMER_INVOCATION_ARGUMENT_ADDRESS;
    uint end = vulformer_fixed_load_u32(frame, 16u) + row + 1u;
    uint window = vulformer_fixed_load_u32(frame, 17u);
    uint origin = vulformer_fixed_load_u32(frame, 18u);
    uint begin = window == 0u || end <= window ? 0u : end - window;
    // Check the ordinal before multiplication so empty capacity tiles never
    // form an address outside the currently published prefix.
    uint length = end - begin;
    if (ordinal > (length - 1u) / tile_capacity)
        return uvec2(0u);
    uint offset = ordinal * tile_capacity;
    return uvec2(begin - origin + offset, min(tile_capacity, length - offset));
}
