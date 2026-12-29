// Canonical block-32 rounding and packing arithmetic.
// Shared by direct and retained GPU candidate writers.
const uint KV_FORMAT_Q4 = 4u;
const uint KV_Q4_MAX_CODE = 15u;
const uint KV_Q4_GROUP_CHANNELS = 16u;
const uint KV_BLOCK_HEADER_WORDS = 1u;
const uint KV_Q4_GROUP_WORDS = KV_BLOCK_HEADER_WORDS + 2u;

uint kv_block_code_width(uint format) {
    return format == KV_FORMAT_Q4 ? 4u : format == 1u ? 8u : 10u;
}

uint kv_block_payload_words(uint format) {
    return format == KV_FORMAT_Q4 ? 2u * KV_Q4_GROUP_WORDS :
        kv_block_code_width(format) + KV_BLOCK_HEADER_WORDS;
}

uint kv_block_group(uint format, uint lane) {
    return format == KV_FORMAT_Q4 ? lane / KV_Q4_GROUP_CHANNELS : 0u;
}

uint kv_block_group_word(uint format, uint lane) {
    return kv_block_group(format, lane) * KV_Q4_GROUP_WORDS;
}

uint kv_block_group_lane(uint format, uint lane) {
    return format == KV_FORMAT_Q4 ? lane % KV_Q4_GROUP_CHANNELS : lane;
}

uint round_even_quotient(uint numerator, uint divisor) {
    uint quotient = numerator / divisor;
    uint remainder = numerator - quotient * divisor;
    return quotient + uint(2u * remainder > divisor ||
                           (2u * remainder == divisor && (quotient & 1u) != 0u));
}

uint canonical_scale_bits(uint maximum_bits, uint limit) {
    if (maximum_bits == 0u) return 0u;
    uint exponent = maximum_bits >> 23u;
    uint mantissa = maximum_bits & 0x7fffffu;
    if (exponent != 0u) mantissa |= 0x800000u;

    // For very small inputs the quotient is subnormal. Even the largest
    // shifted numerator here fits in 32 bits (Q10 exponent 9, shift 8).
    uint base_shift = uint(findMSB(limit));
    uint subnormal_limit = base_shift + 1u;
    if (exponent <= subnormal_limit) {
        uint numerator = exponent == 0u ? mantissa : mantissa << (exponent - 1u);
        return max(1u, round_even_quotient(numerator, limit));
    }

    uint shift = mantissa >= (limit << (23u - base_shift))
                     ? base_shift : base_shift + 1u;
    uint first = mantissa / limit;
    uint remainder = mantissa - first * limit;
    uint rounded = (first << shift) +
                   round_even_quotient(remainder << shift, limit);
    uint result_exponent = exponent - shift;
    if (rounded == 0x1000000u) {
        rounded >>= 1u;
        ++result_exponent;
    }
    return (result_exponent << 23u) | (rounded & 0x7fffffu);
}

// Compare two unsigned 64-bit products after a nonnegative power-of-two
// shift. The overflow bit means the shifted number is larger than any
// unshifted product used below.
bool shift_pair(inout uint high, inout uint low, uint shift) {
    if (shift == 0u) return false;
    if (shift >= 32u) {
        bool overflow = high != 0u ||
                        (shift > 32u && (low >> (64u - shift)) != 0u);
        high = low << (shift - 32u);
        low = 0u;
        return overflow;
    }
    bool overflow = (high >> (32u - shift)) != 0u;
    high = (high << shift) | (low >> (32u - shift));
    low <<= shift;
    return overflow;
}

bool at_least_half_integer(uint value_bits, uint scale_bits, uint code) {
    uint value_exponent = (value_bits >> 23u);
    uint scale_exponent = (scale_bits >> 23u);
    uint value_mantissa = value_bits & 0x7fffffu;
    uint scale_mantissa = scale_bits & 0x7fffffu;
    if (value_exponent != 0u) value_mantissa |= 0x800000u;
    if (scale_exponent != 0u) scale_mantissa |= 0x800000u;
    int difference = int(value_exponent == 0u ? 1u : value_exponent) -
                     int(scale_exponent == 0u ? 1u : scale_exponent);
    uint left_high, left_low, right_high, right_low;
    umulExtended(value_mantissa, 2u, left_high, left_low);
    umulExtended(scale_mantissa, 2u * code - 1u,
                 right_high, right_low);
    if (difference >= 34) return true;
    if (difference <= -34) return false;
    if (difference > 0) {
        if (shift_pair(left_high, left_low, uint(difference))) return true;
    } else if (difference < 0) {
        if (shift_pair(right_high, right_low, uint(-difference))) return false;
    }
    return left_high > right_high ||
           (left_high == right_high && left_low >= right_low);
}

uint canonical_code(uint value_bits, uint scale_bits, uint limit) {
    if ((value_bits & 0x7fffffffu) == 0u || scale_bits == 0u) return 0u;
    uint low = 0u;
    uint high = limit;
    while (low < high) {
        uint middle = (low + high + 1u) / 2u;
        if (at_least_half_integer(value_bits & 0x7fffffffu,
                                  scale_bits, middle)) low = middle;
        else high = middle - 1u;
    }
    return (value_bits & 0x80000000u) != 0u ? uint(-int(low)) : low;
}

uint kv_q4_ordered_bits(uint bits) {
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
}

uint kv_q4_value_bits(uint ordered) {
    return (ordered & 0x80000000u) != 0u ? ordered ^ 0x80000000u : ~ordered;
}

uint kv_q4_shift_sticky(uint value, uint shift) {
    if (shift == 0u) return value;
    if (shift >= 32u) return uint(value != 0u);
    return (value >> shift) | uint((value << (32u - shift)) != 0u);
}

// The nonnegative affine difference uses a 24-bit significand plus guard,
// round and sticky bits. Exponent 255 is a finite extended range here and
// remains integer bits until division by 15 or a bounded code comparison.
uint kv_q4_delta_bits(uint high_bits, uint low_bits) {
    uint high = high_bits & 0x7fffffffu;
    uint low = low_bits & 0x7fffffffu;
    uint larger = max(high, low);
    uint smaller = min(high, low);
    uint larger_exponent = larger >> 23u;
    uint smaller_exponent = smaller >> 23u;
    uint larger_significand = (larger & 0x7fffffu) |
        (larger_exponent == 0u ? 0u : 0x800000u);
    uint smaller_significand = (smaller & 0x7fffffu) |
        (smaller_exponent == 0u ? 0u : 0x800000u);
    uint exponent = max(1u, larger_exponent);
    uint aligned = kv_q4_shift_sticky(smaller_significand << 3u,
                                     exponent - max(1u, smaller_exponent));
    uint raw = larger_significand << 3u;
    raw = ((high_bits ^ low_bits) & 0x80000000u) != 0u ? raw + aligned
                                                      : raw - aligned;
    if (raw == 0u) return 0u;
    const int leading_bit = 26;
    int normalization = min(leading_bit - findMSB(raw), int(exponent) - 1);
    if (normalization < 0)
        raw = kv_q4_shift_sticky(raw, 1u);
    else
        raw <<= uint(normalization);
    exponent = uint(int(exponent) - normalization);

    uint rounded = round_even_quotient(raw, 8u);
    if (rounded == 0x1000000u) {
        rounded >>= 1u;
        ++exponent;
    }
    if (exponent == 1u && rounded < 0x800000u) exponent = 0u;
    return (exponent << 23u) | (rounded & 0x7fffffu);
}

void kv_block_update_bounds(uint format, uint bits, inout uvec2 bounds) {
    if (format == KV_FORMAT_Q4) {
        uint ordered = kv_q4_ordered_bits(bits);
        bounds = uvec2(min(bounds.x, ordered), max(bounds.y, ordered));
    } else {
        bounds.y = max(bounds.y, bits & 0x7fffffffu);
    }
}

uvec2 kv_block_encode_parameters(uint format, uvec2 bounds) {
    if (format == KV_FORMAT_Q4) {
        uint minimum = kv_q4_value_bits(bounds.x);
        uint maximum = kv_q4_value_bits(bounds.y);
        return uvec2(canonical_scale_bits(kv_q4_delta_bits(maximum, minimum),
                                         KV_Q4_MAX_CODE), minimum);
    }
    return uvec2(canonical_scale_bits(bounds.y, format == 1u ? 127u : 511u), 0u);
}

// Integer RNE gives the same finite binary16 bits on all storage variants.
// packHalf2x16 can round ties differently across supported drivers.
uint kv_q4_finite_half_bits(uint bits) {
    const uint maximum_half_as_float_bits = 0x477fe000u;
    const uint half_minimum_midpoint_as_float_bits = 0x33000000u;
    uint magnitude = min(bits & 0x7fffffffu, maximum_half_as_float_bits);
    if (magnitude <= half_minimum_midpoint_as_float_bits) return 0u;
    uint exponent = magnitude >> 23u;
    uint significand = (magnitude & 0x7fffffu) | 0x800000u;
    uint half_magnitude = exponent < 113u
        ? round_even_quotient(significand, 1u << (126u - exponent))
        : ((exponent - 113u) << 10u) + round_even_quotient(significand, 1u << 13u);
    return ((bits >> 16u) & 0x8000u) | half_magnitude;
}

uint kv_q4_group_header(inout uvec2 parameters) {
    uint scale = kv_q4_finite_half_bits(parameters.x);
    uint minimum = kv_q4_finite_half_bits(parameters.y);
    // Use the original FP32 parameters to choose codes unless the stored
    // scale underflowed, in which case this is a constant group.
    if (scale == 0u) parameters.x = 0u;
    return scale | (minimum << 16u);
}

void kv_block_prepare_payload(uint format, uint channels, uvec2 bounds[2],
                              out uvec2 parameters[2], out uint encoded[11]) {
    uint words = kv_block_payload_words(format);
    for (uint word = 0u; word < words; ++word) encoded[word] = 0u;
    parameters[0] = kv_block_encode_parameters(format, bounds[0]);
    parameters[1] = uvec2(0u);
    encoded[0] = parameters[0].x;
    if (format == KV_FORMAT_Q4) {
        encoded[0] = kv_q4_group_header(parameters[0]);
        if (channels > KV_Q4_GROUP_CHANNELS) {
            parameters[1] = kv_block_encode_parameters(format, bounds[1]);
            encoded[KV_Q4_GROUP_WORDS] = kv_q4_group_header(parameters[1]);
        }
    }
}

void kv_block_pack_lane(uint format, uvec2 parameters, uint bits, uint lane,
                        inout uint encoded[11]) {
    uint width = kv_block_code_width(format);
    uint limit = format == KV_FORMAT_Q4 ? KV_Q4_MAX_CODE
                                      : (1u << (width - 1u)) - 1u;
    if (format == KV_FORMAT_Q4) bits = kv_q4_delta_bits(bits, parameters.y);
    uint mask = (1u << width) - 1u;
    uint code = canonical_code(bits, parameters.x, limit) & mask;
    uint bit = kv_block_group_lane(format, lane) * width;
    uint word = kv_block_group_word(format, lane) + KV_BLOCK_HEADER_WORDS + bit / 32u;
    uint shift = bit % 32u;
    encoded[word] |= code << shift;
    if (shift + width > 32u) encoded[word + 1u] |= code >> (32u - shift);
}

float kv_block_value(uint header, uint low_word, uint high_word,
                     uint lane, uint format) {
    uint width = kv_block_code_width(format);
    uint bit = lane * width;
    uint shift = bit % 32u;
    uint code = low_word >> shift;
    if (shift + width > 32u)
        code |= high_word << (32u - shift);
    uint mask = (1u << width) - 1u;
    code &= mask;
    if (format == KV_FORMAT_Q4) {
        vec2 parameters = unpackHalf2x16(header);
        return parameters.x * float(code) + parameters.y;
    }
    int signed_code = code > (mask >> 1u)
                          ? int(code) - int(mask + 1u) : int(code);
    float value = uintBitsToFloat(header) * float(signed_code);
    // A rounded FP32 scale can make an exact scale*code exceed FLT_MAX by a
    // fraction of one ULP. K1 clamps before rounding, so return the largest
    // finite value instead of an infinity in that case.
    if (isinf(value))
        return signed_code < 0 ? -uintBitsToFloat(0x7f7fffffu)
                               : uintBitsToFloat(0x7f7fffffu);
    return value;
}
