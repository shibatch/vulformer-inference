// The shared K window and per-invocation output tile follow llama.cpp:
// ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp
// revision 40b740ad05c531b9d57aca6698c3ed553a9e784c.
// Copyright (c) 2023-2026 The ggml authors. MIT license, see NOTICE.txt.
// Retain the per-format block decoder and the two signed components of
// each INT16 activation. Only the staging window and row reuse change.

#ifdef Q8ACT_REGISTER_ROWS_64
#define TILE_ROWS 64
#define THREAD_ROWS 8
#define K_BLOCKS 2u
#else
#define TILE_ROWS 32
#define THREAD_ROWS 4
#define K_BLOCKS 4u
#endif
#define TILE_COLUMNS 64
#define THREAD_COLUMNS 4
#define GROUP_COLUMNS (TILE_COLUMNS / THREAD_COLUMNS)
#define CONVERTED_BLOCK_WORDS 17u
#define ACTIVATION_BLOCK_VALUES 32u
#define K_BLOCK_GROUP_MASK 7u

#if Q8ACT_WEIGHT_FORMAT == 39 || Q8ACT_WEIGHT_FORMAT == 11 || \
    Q8ACT_INPUT_COMPONENTS != 2 || \
    (TILE_ROWS / THREAD_ROWS) * GROUP_COLUMNS != Q8ACT_LOCAL_SIZE
#error Unsupported packed weights or block-32 INT16 register tile
#endif
#if defined(Q8ACT_PAIRED_REGISTER_WEIGHTS) && \
    (!defined(Q8ACT_REGISTER_ROWS_64) || (Q8ACT_WEIGHT_FORMAT != 12 && Q8ACT_WEIGHT_FORMAT != 13))
#error Paired loads require two adjacent affine K segments
#endif

struct ConvertedBlock {
    ivec4 high0;
    ivec4 high1;
    ivec4 low0;
    ivec4 low1;
    float scale;
    int code_sum;
};

shared DecodedWeightBlock weight_tile[K_BLOCKS * TILE_COLUMNS];
shared ConvertedBlock input_tile[K_BLOCKS * TILE_ROWS];

int vector_code_sum(ivec4 first, ivec4 second) {
    return input_code_sum(first.x, first.y, first.z, first.w,
                          second.x, second.y, second.z, second.w);
}

ConvertedBlock load_converted_block(uint row, uint block) {
    const uint offset = Q8ACT_INPUT_INDEX(row * push_constants.input_row_stride_elements +
                                         block * CONVERTED_BLOCK_WORDS);
    const ivec4 high0 = ivec4(Q8ACT_INPUT_WORDS4(offset + 1u));
    const ivec4 high1 = ivec4(Q8ACT_INPUT_WORDS4(offset + 5u));
    const ivec4 low0 = ivec4(Q8ACT_INPUT_WORDS4(offset + 9u));
    const ivec4 low1 = ivec4(Q8ACT_INPUT_WORDS4(offset + 13u));
    return ConvertedBlock(high0, high1, low0, low1, uintBitsToFloat(q8_buffer.words[offset]),
                          256 * vector_code_sum(high0, high1) + vector_code_sum(low0, low1));
}

float contribution(DecodedWeightBlock weight, ConvertedBlock activation) {
    const Int8DotPair dots = dot_weight_groups_radix256(
        weight, activation.high0.x, activation.high0.y, activation.high0.z, activation.high0.w,
        activation.high1.x, activation.high1.y, activation.high1.z, activation.high1.w,
        activation.low0.x, activation.low0.y, activation.low0.z, activation.low0.w,
        activation.low1.x, activation.low1.y, activation.low1.z, activation.low1.w);
    return block_contribution(weight, activation.scale, dots, activation.code_sum);
}

#ifdef Q8ACT_PAIRED_REGISTER_WEIGHTS
// One load supplies both nibbles of each adjacent segment pair.
void load_weight_pair(uint column, uint block, uint blocks,
                      out DecodedWeightBlock even, out DecodedWeightBlock odd) {
    const DecodedWeightBlock zero = DecodedWeightBlock(0.0, 0.0, 0.0,
        0, 0, 0, 0, 0, 0, 0, 0);
    even = zero;
    odd = zero;
    if (column >= push_constants.n_end || block >= blocks) return;
    const uint row = VULFORMER_BLOCK_OFFSET(column * push_constants.weight_row_stride_bytes);
    const uint offset = weight_block_byte(row, block);
    if (offset + Q8ACT_WEIGHT_BLOCK_BYTES > VULFORMER_BLOCK_LIMIT(push_constants.logical_weight_bytes)) return;
    const uint segment = block & K_BLOCK_GROUP_MASK;
    const uvec4 header = load_weight_words4(offset);
    const vec2 base_scale = unpackHalf2x16(header.x);
    const uint shift = (segment & 3u) * 8u;
    const uint high_scale = (header.w & 0x0f0f0f0fu) |
        ((header.y & 0xc0c0c0c0u) >> 2u);
    const uint high_min = ((header.w & 0xf0f0f0f0u) >> 4u) |
        ((header.z & 0xc0c0c0c0u) >> 2u);
    const uint scales = (segment < 4u ? header.y : high_scale) >> shift;
    const uint minima = (segment < 4u ? header.z : high_min) >> shift;
    const uint payload = offset + (Q8ACT_WEIGHT_FORMAT == 13 ? 48u : 16u) +
                         (segment >> 1u) * 32u;
    const uvec4 words0 = load_weight_words4(payload);
    const uvec4 words1 = load_weight_words4(payload + 16u);
    const uvec4 qmask = uvec4(0x0f0f0f0fu);
    ivec4 low0 = ivec4(words0 & qmask);
    ivec4 low1 = ivec4(words1 & qmask);
#if Q8ACT_WEIGHT_FORMAT == 13
    // The same two vectors carry one high bit per segment in each byte.
    const uvec4 plane0 = load_weight_words4(offset + 16u) >> segment;
    const uvec4 plane1 = load_weight_words4(offset + 32u) >> segment;
    low0 |= ivec4((plane0 & uvec4(0x01010101u)) << 4u);
    low1 |= ivec4((plane1 & uvec4(0x01010101u)) << 4u);
#endif
    even = DecodedWeightBlock(base_scale.x * float(scales & 63u),
        base_scale.y * float(minima & 63u), 0.0,
        low0.x, low0.y, low0.z, low0.w, low1.x, low1.y, low1.z, low1.w);
    if (block + 1u == blocks) return;
    ivec4 high0 = ivec4((words0 >> 4u) & qmask);
    ivec4 high1 = ivec4((words1 >> 4u) & qmask);
#if Q8ACT_WEIGHT_FORMAT == 13
    high0 |= ivec4((plane0 & uvec4(0x02020202u)) << 3u);
    high1 |= ivec4((plane1 & uvec4(0x02020202u)) << 3u);
#endif
    odd = DecodedWeightBlock(base_scale.x * float((scales >> 8u) & 63u),
        base_scale.y * float((minima >> 8u) & 63u), 0.0,
        high0.x, high0.y, high0.z, high0.w, high1.x, high1.y, high1.z, high1.w);
}

#endif

void main() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    vulformer_initialize_projection_weights();
    q8act_current_input_address = vulformer_invocation_pointer(0u);
#endif
    const uint lane = gl_LocalInvocationID.x;
    const uint group_row = gl_WorkGroupID.y * TILE_ROWS;
    const uint group_column = push_constants.n_begin + gl_WorkGroupID.x * TILE_COLUMNS;
#ifdef Q8ACT_REGISTER_ROWS_64
    const uint row_step = TILE_ROWS / THREAD_ROWS;
    const uint column_step = GROUP_COLUMNS;
    const uint thread_row = lane / GROUP_COLUMNS;
    const uint thread_column = lane % GROUP_COLUMNS;
#else
    const uint row_step = 1u;
    const uint column_step = 1u;
    const uint thread_row = (lane / GROUP_COLUMNS) * THREAD_ROWS;
    const uint thread_column = (lane % GROUP_COLUMNS) * THREAD_COLUMNS;
#endif
    const uint blocks = (push_constants.K + ACTIVATION_BLOCK_VALUES - 1u) / ACTIVATION_BLOCK_VALUES;
    float accumulators[THREAD_ROWS][THREAD_COLUMNS];
    [[unroll]] for (uint i = 0; i < THREAD_ROWS; ++i)
        [[unroll]] for (uint j = 0; j < THREAD_COLUMNS; ++j)
            accumulators[i][j] = 0.0;

    for (uint base = 0; base < blocks; base += K_BLOCKS) {
#ifdef Q8ACT_PAIRED_REGISTER_WEIGHTS
        for (uint column = lane; column < TILE_COLUMNS; column += Q8ACT_LOCAL_SIZE) {
            DecodedWeightBlock even, odd;
            load_weight_pair(group_column + column, base, blocks, even, odd);
            weight_tile[column] = even;
            weight_tile[TILE_COLUMNS + column] = odd;
        }
#else
        for (uint slot = lane; slot < K_BLOCKS * TILE_COLUMNS; slot += Q8ACT_LOCAL_SIZE) {
            const uint block = base + slot / TILE_COLUMNS;
            const uint column = group_column + slot % TILE_COLUMNS;
            DecodedWeightBlock weight = DecodedWeightBlock(0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0);
            if (column < push_constants.n_end && block < blocks) {
                const uint row = VULFORMER_BLOCK_OFFSET(column * push_constants.weight_row_stride_bytes);
                const uint offset = weight_block_byte(row, block);
                if (offset + Q8ACT_WEIGHT_BLOCK_BYTES <= VULFORMER_BLOCK_LIMIT(push_constants.logical_weight_bytes))
                    weight = decode_weight_block(offset, block & K_BLOCK_GROUP_MASK, 0u);
            }
            weight_tile[slot] = weight;
        }
#endif
        for (uint slot = lane; slot < K_BLOCKS * TILE_ROWS; slot += Q8ACT_LOCAL_SIZE) {
            const uint block = base + slot / TILE_ROWS;
            const uint row = group_row + slot % TILE_ROWS;
            ConvertedBlock activation = ConvertedBlock(ivec4(0), ivec4(0), ivec4(0), ivec4(0), 0.0, 0);
            if (row < push_constants.M && block < blocks)
                activation = load_converted_block(row, block);
            input_tile[slot] = activation;
        }
        barrier();
        [[unroll]] for (uint step = 0; step < K_BLOCKS; ++step) {
            [[unroll]] for (uint i = 0; i < THREAD_ROWS; ++i) {
                const ConvertedBlock activation = input_tile[step * TILE_ROWS + thread_row + i * row_step];
                [[unroll]] for (uint j = 0; j < THREAD_COLUMNS; ++j) {
                    const DecodedWeightBlock weight =
                        weight_tile[step * TILE_COLUMNS + thread_column + j * column_step];
                    accumulators[i][j] += contribution(weight, activation);
                }
            }
        }
        barrier();
    }

    [[unroll]] for (uint i = 0; i < THREAD_ROWS; ++i) {
        const uint row = group_row + thread_row + i * row_step;
        if (row >= push_constants.M) continue;
        [[unroll]] for (uint j = 0; j < THREAD_COLUMNS; ++j) {
            const uint column = group_column + thread_column + j * column_step;
            if (column < push_constants.n_end)
                q8act_store_output(row * push_constants.output_row_stride_elements + column,
                                   accumulators[i][j] + q8act_bias_value(VULFORMER_BIAS_INDEX(column)));
        }
    }
}
