// Correctly round A / 32639 to normal binary32, applying the shared scale
// floor. GPU floating division can differ by an ULP from that frozen rule.
// Split the 39-bit numerator into two exact 32-bit constant divisions; this
// requires neither Float64 nor Int64 device support.
float vulformer_int16_block_scale(float maximum) {
    if (maximum == 0.0) return 0.0;
    const uint bits = floatBitsToUint(maximum);
    uint exponent = bits >> 23u;
    const uint significand = (bits & 0x007fffffu) | 0x00800000u;
    const uint shift = significand < 32639u * 512u ? 15u : 14u;
    if (exponent <= shift) return uintBitsToFloat(0x00800000u);
    const uint first = significand / 32639u;
    const uint remainder = significand - first * 32639u;
    const uint low = remainder << shift;
    const uint tail = low / 32639u;
    const uint residual = low - tail * 32639u;
    // The odd divisor makes a half-way remainder impossible.
    uint rounded = (first << shift) + tail + uint(2u * residual > 32639u);
    exponent -= shift;
    if (rounded == 0x01000000u) {
        rounded >>= 1u;
        ++exponent;
    }
    return uintBitsToFloat((exponent << 23u) | (rounded & 0x007fffffu));
}

// Retain the low bits of an exact INT32 dot when applying two FP32 scales.
// Q8 KV's coarser requantization can amplify an extra intermediate rounding
// across layers. Compensated products recover those residuals with FP32 FMA;
// no Float64 capability, extra dot or retained buffer is required.
// The caller bounds |sum| below2^29, so int(float(sum)) cannot overflow.
float vulformer_scaled_int16_dot(int sum, float query_scale, float key_scale) {
    precise float high = float(sum);
    precise float low = float(sum - int(high));
    precise float product = high * query_scale;
    precise float error = fma(high, query_scale, -product) + low * query_scale;
    precise float scaled = product * key_scale;
    // Preserve overflow for a subsequent softcap; its residual inf - inf
    // would otherwise turn a saturating score into NaN for finite Q/K.
    if (isinf(scaled)) return scaled;
    precise float remainder = fma(product, key_scale, -scaled) + error * key_scale;
    return scaled + remainder;
}
