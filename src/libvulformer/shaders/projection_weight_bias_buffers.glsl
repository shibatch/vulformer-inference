#ifndef VULFORMER_PROJECTION_WEIGHT_BIAS_BUFFERS
#define VULFORMER_PROJECTION_WEIGHT_BIAS_BUFFERS

// Native and fixed-table projections retain one weight/bias access contract.
// The fixed variant uses the same per-device table as activation operands.
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
layout(set = 0, binding = 0, std430) readonly buffer WeightBuffer {
    uint words[];
} weight_buffer;
layout(set = 0, binding = 2, std430) readonly buffer BiasBuffer {
    float values[];
} bias_buffer;
#endif

#endif
