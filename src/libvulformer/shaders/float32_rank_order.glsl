// Exact finite binary32 ranking shared by greedy and stable filtering.
// Signed zero is one numeric tie; callers separately reject/handle NaNs.
#ifndef VULFORMER_FLOAT32_RANK_ORDER
#define VULFORMER_FLOAT32_RANK_ORDER
uint vulformer_float32_rank_key(uint bits) {
    if ((bits & 0x7fffffffu) == 0u) return 0x80000000u;
    return (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
}
#endif
