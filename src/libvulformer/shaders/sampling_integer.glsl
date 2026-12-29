// Exact sampling representation shared by the GPU preparation and selector.
// Callers enable shaderInt64; no FP64 arithmetic or device RNG is used.
#ifndef VULFORMER_SAMPLING_INTEGER
#define VULFORMER_SAMPLING_INTEGER

// Exact high word of raw64 * total. The CPU reference uses the same word
// decomposition; independent 128-bit test arithmetic supplies its oracle.
uint64_t sampling_multiply_high(uint64_t left, uint64_t right) {
    uint64_t low = uint64_t(uint(left)) * uint64_t(uint(right));
    uint64_t middle = (left >> 32u) * uint64_t(uint(right)) + (low >> 32u);
    uint64_t cross = uint64_t(uint(left)) * (right >> 32u) + uint64_t(uint(middle));
    return (left >> 32u) * (right >> 32u) + (middle >> 32u) + (cross >> 32u);
}

// Word-aligned UInt64 storage shared by mass preparation, prefix and selector.
uint64_t sampling_load_u64(uvec2 address, uint index) {
    return uint64_t(vulformer_fixed_load_u32(address, index * 2u)) |
        (uint64_t(vulformer_fixed_load_u32(address, index * 2u + 1u)) << 32u);
}
void sampling_store_u64(uvec2 address, uint index, uint64_t value) {
    vulformer_fixed_store_u32(address, index * 2u, uint(value));
    vulformer_fixed_store_u32(address, index * 2u + 1u, uint(value >> 32u));
}

// Exact ceil(total*p) from admitted positive binary32 p<=1. The significand
// product has two integer words; tiny p still includes one positive entry.
uint64_t sampling_nucleus_threshold(uint64_t total, uint bits) {
    uint exponent = (bits >> 23u) & 255u;
    uint64_t significand = uint64_t((bits & 0x7fffffu) |
                                   (exponent != 0u ? 0x800000u : 0u));
    uint right = exponent != 0u ? 150u - exponent : 149u;
    uint64_t low = total * significand;
    uint64_t high = sampling_multiply_high(total, significand);
    if (right >= 128u) return 1ul;
    if (right >= 64u) {
        uint shift = right - 64u;
        bool remainder = low != 0ul ||
            (shift != 0u && (high & ((1ul << shift) - 1ul)) != 0ul);
        return (high >> shift) + uint64_t(remainder);
    }
    bool remainder = (low & ((1ul << right) - 1ul)) != 0ul;
    return ((low >> right) | (high << (64u - right))) + uint64_t(remainder);
}

uint sampling_shift_right_jam(uint value, uint distance) {
    if (distance == 0u) return value;
    if (distance >= 32u) return uint(value != 0u);
    return (value >> distance) | uint((value & ((1u << distance) - 1u)) != 0u);
}

// Rare denormal path: exact positive magnitude of the binary32 subtraction
// maximum-value, rounded to nearest-even. Guard/round/sticky bits avoid
// relying on an implementation's arithmetic denormal-preservation mode.
uint sampling_subtract_magnitudes(uint maximum_bits, uint value_bits) {
    uint a = maximum_bits & 0x7fffffffu;
    uint b = value_bits & 0x7fffffffu;
    if (a < b) { uint temporary = a; a = b; b = temporary; }
    uint exponent = max(1u, a >> 23u);
    uint other_exponent = max(1u, b >> 23u);
    uint left = ((a & 0x7fffffu) | ((a >> 23u) != 0u ? 0x800000u : 0u)) << 3u;
    uint right = ((b & 0x7fffffu) | ((b >> 23u) != 0u ? 0x800000u : 0u)) << 3u;
    right = sampling_shift_right_jam(right, exponent - other_exponent);
    uint significand = ((maximum_bits ^ value_bits) & 0x80000000u) != 0u
        ? left + right : left - right;
    if (significand == 0u) return 0u;
    if (significand >= (1u << 27u)) {
        significand = sampling_shift_right_jam(significand, 1u);
        ++exponent;
    }
    while (significand < (1u << 26u) && exponent > 1u) {
        significand <<= 1u;
        --exponent;
    }
    uint whole = significand >> 3u;
    uint remainder = significand & 7u;
    whole += uint(remainder > 4u || (remainder == 4u && (whole & 1u) != 0u));
    if (whole >= (1u << 24u)) { whole >>= 1u; ++exponent; }
    if (exponent >= 255u) return 0x7f800000u;
    if (exponent == 1u && whole < (1u << 23u)) exponent = 0u;
    return (exponent << 23u) | (whole & 0x7fffffu);
}

// Normal operands/results use the ordinary FP32 subtraction. Only a denormal
// operand or result needs integer reconstruction; overflow keeps weight zero.
uint sampling_difference_bits(uint maximum_bits, uint value_bits) {
    uint difference = floatBitsToUint(uintBitsToFloat(maximum_bits) -
                                      uintBitsToFloat(value_bits)) & 0x7fffffffu;
    if ((maximum_bits & 0x7f800000u) != 0u &&
        (value_bits & 0x7f800000u) != 0u &&
        (difference & 0x7f800000u) != 0u) return difference;
    return sampling_subtract_magnitudes(maximum_bits, value_bits);
}

float sampling_normalized_mantissa(uint bits) {
    uint fraction = bits & 0x7fffffu;
    if ((bits >> 23u) == 0u)
        fraction = (fraction << (23 - findMSB(fraction))) & 0x7fffffu;
    return uintBitsToFloat(0x3f800000u | fraction);
}

int sampling_binary_exponent(uint bits) {
    return (bits >> 23u) != 0u ? int(bits >> 23u) - 127
                              : findMSB(bits & 0x7fffffu) - 149;
}

// Binary32-to-integer RNE, including tiny weights, without FP64 or ambient
// rounding-mode dependence. q follows the actual pre-nucleus candidate count.
uint64_t sampling_round_mass(float weight, uint q) {
    uint bits = floatBitsToUint(weight);
    uint exponent = (bits >> 23u) & 255u;
    uint64_t significand = uint64_t((bits & 0x7fffffu) |
                                      (exponent != 0u ? 0x800000u : 0u));
    int shift = int(q) + (exponent != 0u ? int(exponent) - 150 : -149);
    if (shift >= 0) return max(1ul, significand << uint(shift));
    uint right = uint(-shift);
    if (right >= 64u) return 1ul;
    uint64_t whole = significand >> right;
    uint64_t remainder = significand & ((1ul << right) - 1ul);
    uint64_t halfway = 1ul << (right - 1u);
    return max(1ul, whole + uint64_t(remainder > halfway ||
                          (remainder == halfway && (whole & 1ul) != 0ul)));
}

// Normalize before division, so a legal subnormal temperature cannot flush
// to zero. Power-of-two scaling preserves quotient accuracy in the only range
// where exp can affect the integer mass; proven endpoint shortcuts avoid FTZ.
uint64_t sampling_prepare_mass(uint maximum_bits, uint value_bits,
                               uint temperature_bits, uint q) {
    uint difference = sampling_difference_bits(maximum_bits, value_bits);
    if (difference == 0u) return 1ul << q;
    if (difference == 0x7f800000u) return 1ul;
    int delta = sampling_binary_exponent(difference) -
                sampling_binary_exponent(temperature_bits);
    // exp(-128)*2^63 <0.5; exp(-x) rounds to1 for0<=x<2^-25.
    if (delta >= 8) return 1ul;
    if (delta <= -26) return 1ul << q;
    precise float ratio = sampling_normalized_mantissa(difference) /
                          sampling_normalized_mantissa(temperature_bits);
    precise float score = -ldexp(ratio, delta);
    // exp(-45)*2^63 <0.5, even at the allowed exp approximation error.
    if (score <= -45.0) return 1ul;
    return sampling_round_mass(clamp(exp(score), 0.0, 1.0), q);
}

#endif
