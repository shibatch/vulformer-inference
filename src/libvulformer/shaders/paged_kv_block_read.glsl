#include "paged_kv_block_codec.glsl"

// The ordinary page-summary readers address logical (token, KV head,
// channel) values. This one decoder maps those indices to the canonical K1
// block-32 payload; queries, softmax and the output remain Float32.
uvec2 kv_block_address(uint logical, uint head_dim) {
    uint row_width = params.kv_head_count * head_dim;
    uint token = logical / row_width;
    uint within_row = logical % row_width;
    uint head = within_row / head_dim;
    uint channel = within_row % head_dim;
    uint blocks_per_head = (head_dim + 31u) / 32u;
    uint payload_words = kv_block_payload_words(params.kv_format);
    uint block = ((token * params.kv_head_count + head) * blocks_per_head +
                  channel / 32u) * payload_words;
    return uvec2(block, channel % 32u);
}

#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && defined(VULFORMER_SUMMARY_CURRENT_ROOTS)
#define KV_KEY_WORD(word) vulformer_fixed_load_u32(summary_key_root, word)
#define KV_VALUE_WORD(word) vulformer_fixed_load_u32(summary_value_root, word)
#elif defined(VULFORMER_FIXED_STORAGE_PRIMARY)
#define KV_KEY_WORD(word) vulformer_fixed_load_u32(params.key_address, word)
#define KV_VALUE_WORD(word) vulformer_fixed_load_u32(params.value_address, word)
#else
#define KV_KEY_WORD(word) keys[word]
#define KV_VALUE_WORD(word) values[word]
#endif

float kv_key_at(uint logical) {
    uvec2 address = kv_block_address(logical, params.key_dim);
    address.x += kv_block_group_word(params.kv_format, address.y);
    address.y = kv_block_group_lane(params.kv_format, address.y);
    uint width = kv_block_code_width(params.kv_format);
    uint bit = address.y * width;
    uint word = address.x + KV_BLOCK_HEADER_WORDS + bit / 32u;
    uint high = bit % 32u + width > 32u
                    ? KV_KEY_WORD(word + 1u) : 0u;
    return kv_block_value(KV_KEY_WORD(address.x),
                          KV_KEY_WORD(word), high, address.y,
                          params.kv_format);
}

float kv_value_at(uint logical) {
    // Compact MLA stores only the latent K in blocks. Its rotary V is the
    // original finite Float32 bit pattern in the same uint-word descriptor.
    if (params.rotary_key_dim != 0u)
        return uintBitsToFloat(KV_VALUE_WORD(logical));
    uvec2 address = kv_block_address(logical, params.value_dim);
    address.x += kv_block_group_word(params.kv_format, address.y);
    address.y = kv_block_group_lane(params.kv_format, address.y);
    uint width = kv_block_code_width(params.kv_format);
    uint bit = address.y * width;
    uint word = address.x + KV_BLOCK_HEADER_WORDS + bit / 32u;
    uint high = bit % 32u + width > 32u
                    ? KV_VALUE_WORD(word + 1u) : 0u;
    return kv_block_value(KV_VALUE_WORD(address.x),
                          KV_VALUE_WORD(word), high, address.y,
                          params.kv_format);
}
