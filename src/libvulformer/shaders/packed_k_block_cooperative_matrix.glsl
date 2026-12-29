// llama.cpp's Vulkan GEMM kernel structure was used as a reference for
// cooperative matrix tiling and packed-weight loading.
// Source: llama.cpp v1.1.0, ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp
// (MIT License, see NOTICE.txt).

// Each 32-value K segment has its own weight scales. Apply them to the
// reconstructed INT16 dot before adding the segment to the FP32 accumulator.
#define TILE_ROWS 16
#define TILE_COLUMNS 64
#define SEGMENT_DEPTH 32
#define WORDS_PER_COMPONENT (SEGMENT_DEPTH / 4)
#define WORDS_PER_INPUT_SEGMENT (1 + 2 * WORDS_PER_COMPONENT)
#define MATRIX(T, M, N, U) coopmat<T, gl_ScopeWorkgroup, M, N, U>

// Producers already have four signed codes per word. The matrix loads
// interpret those bytes as INT8 and take their stride in 32-bit words.
shared int input_high[TILE_ROWS * WORDS_PER_COMPONENT];
shared int input_low[TILE_ROWS * WORDS_PER_COMPONENT];
shared int weight_codes[TILE_COLUMNS * WORDS_PER_COMPONENT];
shared float input_scales[TILE_ROWS];
shared float weight_scales[TILE_COLUMNS];
#if Q8ACT_WEIGHT_FORMAT == 14
shared int weight_second_half[TILE_COLUMNS * WORDS_PER_COMPONENT];
shared float weight_second_scales[TILE_COLUMNS];

float scale_dot(const in uint row, const in uint column, const in float first,
                const in float second) {
    return Q8ACT_TWO_SCALE_K_CONTRIBUTION(input_scales[row], weight_scales[column],
        weight_second_scales[column], first, second);
}
#else
shared int input_sums[TILE_ROWS];
shared float weight_minima[TILE_COLUMNS];

float scale_dot(const in uint row, const in uint column, const in float dot) {
    return Q8ACT_AFFINE_K_CONTRIBUTION(input_scales[row], weight_scales[column],
        weight_minima[column], dot, input_sums[row]);
}
#endif

MATRIX(int, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) int16_dot(
    MATRIX(int8_t, TILE_ROWS, SEGMENT_DEPTH, gl_MatrixUseA) high,
    MATRIX(int8_t, TILE_ROWS, SEGMENT_DEPTH, gl_MatrixUseA) low,
    MATRIX(int8_t, SEGMENT_DEPTH, TILE_COLUMNS, gl_MatrixUseB) weight) {
    MATRIX(int, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) zero =
        MATRIX(int, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator)(0);
    // Reconstruct the same signed dot as the packed integer-dot kernel.
    return coopMatMulAdd(high, weight, zero) * 256 + coopMatMulAdd(low, weight, zero);
}

float write_output(const in uint row, const in uint column, const in float value,
                   const in uint first_row, const in uint first_column) {
    const uint m = first_row + row;
    const uint n = first_column + column;
    if (m < push_constants.M && n < push_constants.n_end)
        q8act_store_output(m * push_constants.output_row_stride_elements + n,
            value + q8act_bias_value(VULFORMER_BIAS_INDEX(n)));
    return value;
}

void main() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    vulformer_initialize_projection_weights();
    q8act_current_input_address = vulformer_invocation_pointer(0u);
#endif
    const uint lane = gl_LocalInvocationID.x;
    const uint output_columns = push_constants.n_end - push_constants.n_begin;
    const uint column_groups = (output_columns + TILE_COLUMNS - 1u) / TILE_COLUMNS;
    const uint first_column = push_constants.n_begin +
        (gl_WorkGroupID.x % column_groups) * TILE_COLUMNS;
    const uint first_row = (gl_WorkGroupID.x / column_groups) * TILE_ROWS;
    MATRIX(float, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) result =
        MATRIX(float, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator)(0.0);
    const uint segments = (push_constants.K + SEGMENT_DEPTH - 1u) / SEGMENT_DEPTH;
    for (uint segment = 0u; segment < segments; ++segment) {
        if (lane < TILE_ROWS) {
            const uint row = first_row + lane;
            const bool row_in_range = row < push_constants.M;
            const uint src = row * push_constants.input_row_stride_elements +
                segment * WORDS_PER_INPUT_SEGMENT;
            input_scales[lane] = row_in_range
                ? uintBitsToFloat(q8_buffer.words[Q8ACT_INPUT_INDEX(src)]) : 0.0;
#if Q8ACT_WEIGHT_FORMAT != 14
            int sum = 0;
#endif
            for (uint word = 0u; word < WORDS_PER_COMPONENT; ++word) {
                const int high = row_in_range
                    ? int(q8_buffer.words[Q8ACT_INPUT_INDEX(src + 1u + word)]) : 0;
                const int low = row_in_range
                    ? int(q8_buffer.words[
                        Q8ACT_INPUT_INDEX(src + 1u + WORDS_PER_COMPONENT + word)]) : 0;
                const uint dst = lane * WORDS_PER_COMPONENT + word;
                input_high[dst] = high;
                input_low[dst] = low;
#if Q8ACT_WEIGHT_FORMAT != 14
                sum += dotPacked4x8EXT(high, 0x01010101) * 256 +
                    dotPacked4x8EXT(low, 0x01010101);
#endif
            }
#if Q8ACT_WEIGHT_FORMAT != 14
            input_sums[lane] = sum;
#endif
        }
        for (uint column = lane; column < TILE_COLUMNS; column += Q8ACT_LOCAL_SIZE) {
            const uint n = first_column + column;
            const uint src = weight_block_byte(
                n * push_constants.weight_row_stride_bytes, segment);
            DecodedWeightBlock weight = DecodedWeightBlock(
                0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0);
            if (n < push_constants.n_end &&
                src + Q8ACT_WEIGHT_BLOCK_BYTES <= push_constants.logical_weight_bytes)
                weight = decode_weight_block(src, segment & 7u, 0u);
            weight_scales[column] = weight.scale;
            const uint dst = column * WORDS_PER_COMPONENT;
            weight_codes[dst] = weight.group0;
            weight_codes[dst + 1u] = weight.group1;
            weight_codes[dst + 2u] = weight.group2;
            weight_codes[dst + 3u] = weight.group3;
            weight_codes[dst + 4u] = weight.group4;
            weight_codes[dst + 5u] = weight.group5;
            weight_codes[dst + 6u] = weight.group6;
            weight_codes[dst + 7u] = weight.group7;
#if Q8ACT_WEIGHT_FORMAT == 14
            // Q6_K has a separate scale for the second 16-value half.
            weight_second_scales[column] = weight.secondary_scale;
            weight_second_half[dst] = 0;
            weight_second_half[dst + 1u] = 0;
            weight_second_half[dst + 2u] = 0;
            weight_second_half[dst + 3u] = 0;
            weight_second_half[dst + 4u] = weight.group4;
            weight_second_half[dst + 5u] = weight.group5;
            weight_second_half[dst + 6u] = weight.group6;
            weight_second_half[dst + 7u] = weight.group7;
#else
            weight_minima[column] = weight.minimum;
#endif
        }
        barrier();
        MATRIX(int8_t, TILE_ROWS, SEGMENT_DEPTH, gl_MatrixUseA) high, low;
        MATRIX(int8_t, SEGMENT_DEPTH, TILE_COLUMNS, gl_MatrixUseB) weight;
        coopMatLoad(high, input_high, 0u, WORDS_PER_COMPONENT, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(low, input_low, 0u, WORDS_PER_COMPONENT, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(weight, weight_codes, 0u, WORDS_PER_COMPONENT, gl_CooperativeMatrixLayoutColumnMajor);
        MATRIX(int, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) sum =
            int16_dot(high, low, weight);
#if Q8ACT_WEIGHT_FORMAT == 14
        coopMatLoad(weight, weight_second_half, 0u, WORDS_PER_COMPONENT, gl_CooperativeMatrixLayoutColumnMajor);
        MATRIX(int, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) second =
            int16_dot(high, low, weight);
        sum -= second;
        MATRIX(float, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) second_float =
            MATRIX(float, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator)(second);
#endif
        MATRIX(float, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator) contribution =
            MATRIX(float, TILE_ROWS, TILE_COLUMNS, gl_MatrixUseAccumulator)(sum);
#if Q8ACT_WEIGHT_FORMAT == 14
        coopMatPerElementNV(contribution, contribution, scale_dot, second_float);
#else
        coopMatPerElementNV(contribution, contribution, scale_dot);
#endif
        result += contribution;
        barrier();
    }
    coopMatPerElementNV(result, result, write_output, first_row, first_column);
}
