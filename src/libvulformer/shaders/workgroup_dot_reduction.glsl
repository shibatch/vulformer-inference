// Both scalar and packed consumers supply lane partials in vector-major order.
// Keep the packed consumer's tree and barriers: the final pair is owned by lane
// zero and needs no following barrier because only that lane publishes output.
#if VULFORMER_DOT_LANES != 32 && VULFORMER_DOT_LANES != 64 && VULFORMER_DOT_LANES != 128
#error Unsupported workgroup dot reduction width
#endif
#ifdef VULFORMER_DOT_SUBGROUP32
// Relative exchange follows the existing fixed tree, rather than the
// implementation-dependent order of subgroupAdd. Call every lane uniformly;
// only subgroup lane zero publishes the result. The caller owns lane mapping.
float vulformer_reduce_dot_register(float value, uint lane) {
    for (uint width = 16u; width != 0u; width >>= 1u) {
        const float peer = subgroupShuffleDown(value, width);
        if (lane < width) value += peer;
    }
    return value;
}
#endif
void vulformer_reduce_dot_step(uint local, uint width) {
    if (local < width) {
        for (uint vector = 0u; vector < VULFORMER_DOT_VECTORS; ++vector) {
            const uint offset = vector * VULFORMER_DOT_LANES + local;
            partial_sums[offset] += partial_sums[offset + width];
        }
    }
    barrier();
}
void vulformer_reduce_dot_partials(uint local) {
    barrier();
#if VULFORMER_DOT_LANES == 128
    vulformer_reduce_dot_step(local, 64u);
#endif
#if VULFORMER_DOT_LANES == 64 || VULFORMER_DOT_LANES == 128
    vulformer_reduce_dot_step(local, 32u);
#endif
    vulformer_reduce_dot_step(local, 16u);
    vulformer_reduce_dot_step(local, 8u);
    vulformer_reduce_dot_step(local, 4u);
    vulformer_reduce_dot_step(local, 2u);
    if (local == 0u) {
        for (uint vector = 0u; vector < VULFORMER_DOT_VECTORS; ++vector) {
            const uint offset = vector * VULFORMER_DOT_LANES;
            partial_sums[offset] += partial_sums[offset + 1u];
        }
    }
}
