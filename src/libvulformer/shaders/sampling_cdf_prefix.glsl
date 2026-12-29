// One owner for the exact256-lane integer mass prefix used by CDF selection
// and nucleus filtering. Include after sampling_integer.glsl.
#ifndef VULFORMER_SAMPLING_CDF_PREFIX
#define VULFORMER_SAMPLING_CDF_PREFIX
shared uint64_t sampling_prefix[256];
shared uint sampling_invalid_lane[256];
shared uint sampling_invalid_row;
shared uint64_t sampling_total;

// Partition a row into contiguous lane ranges, then scan their sums. The
// first barrier protects lane publication. Lane0 returns after publishing the
// shared scan; callers add their target/cutoff and then execute the REQUIRED
// second barrier before any other lane reads these shared results.
void sampling_scan_masses(uvec2 address, uint row, uint width,
                          out uint begin, out uint end, out uint64_t sum) {
    uint lane = gl_LocalInvocationID.x;
    uint chunk = width / 256u + uint(width % 256u != 0u);
    begin = lane * chunk;
    end = begin < width ? begin + min(chunk, width - begin) : begin;
    sum = 0ul;
    uint invalid = 0u;
    for (uint index = begin; index < end; ++index) {
        uint64_t mass = sampling_load_u64(address, row * width + index);
        uint64_t next = sum + mass;
        invalid |= uint(next < sum);
        sum = next;
    }
    sampling_prefix[lane] = sum;
    sampling_invalid_lane[lane] = invalid;
    barrier();
    if (lane == 0u) {
        uint64_t total = 0ul;
        uint bad = 0u;
        for (uint part = 0u; part < 256u; ++part) {
            uint64_t mass = sampling_prefix[part];
            sampling_prefix[part] = total;
            uint64_t next = total + mass;
            bad |= sampling_invalid_lane[part] | uint(next < total);
            total = next;
        }
        sampling_total = total;
        sampling_invalid_row = bad | uint(total == 0ul || total > (1ul << 63u));
    }
}
#endif
