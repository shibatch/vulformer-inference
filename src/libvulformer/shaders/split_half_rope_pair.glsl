// One invocation owns a rotated prefix pair or two copied suffix coordinates.
// Pair indices remain disjoint for exact in-place execution, including odd tails.
uvec2 vulformer_split_half_pair(uint pair, uint pairing_span) {
    uint half_span = pairing_span / 2u;
    if (pair < half_span) return uvec2(pair, half_span + pair);
    uint suffix = pairing_span + 2u * (pair - half_span);
    return uvec2(suffix, suffix + 1u);
}
