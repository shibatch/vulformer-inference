#ifndef VULFORMER_FIXED_STORAGE_FP32
#define VULFORMER_FIXED_STORAGE_FP32

#ifdef VULFORMER_BUFFER_DEVICE_ADDRESS
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
// Invocation pointers are byte addresses. Their existing buffer owners pin
// storage until completion; no descriptor lookup or new storage is involved.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer InvocationWords {
    uint words[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer InvocationReadWords {
    uint words[];
};
// Packed consumers may read four adjacent words with only word alignment.
// The view changes neither payload alignment nor its validated extent.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer InvocationReadWordVectors {
    uvec4 words[];
};
// Add a byte displacement without losing the carry into the high word.
uvec2 vulformer_address_offset(uvec2 address, uint bytes) {
    uint carry;
    uint low = uaddCarry(address.x, bytes, carry);
    return uvec2(low, address.y + carry);
}
uint vulformer_fixed_load_u32(uvec2 address, uint element) {
    return InvocationWords(address).words[element];
}
uvec4 vulformer_fixed_load_u32x4(uvec2 address, uint element) {
    // Make one complete byte address, including carry, for the vector read.
    // Repeated scalar access chains otherwise repeat this 64-bit arithmetic.
    uvec2 first = vulformer_address_offset(address, element << 2u);
    first.y += element >> 30u;
    return InvocationReadWordVectors(first).words[0];
}
float vulformer_fixed_load_f32(uvec2 address, uint element) {
    return uintBitsToFloat(vulformer_fixed_load_u32(address, element));
}
void vulformer_fixed_store_u32(uvec2 address, uint element, uint value) {
    InvocationWords(address).words[element] = value;
}
void vulformer_fixed_store_f32(uvec2 address, uint element, float value) {
    vulformer_fixed_store_u32(address, element, floatBitsToUint(value));
}
// Align a halfword pointer down only for the existing whole-word CAS. The
// allocation owner pads the final physical word; logical output extents stay
// unchanged, including views starting at the second halfword.
#define VULFORMER_HALFWORD_BASE(address) (((address).x & 3u) >> 1u)
#define VULFORMER_HALFWORD_WORD(address, word) InvocationWords(uvec2((address).x & ~3u, (address).y)).words[word]
#else
// A sealed per-device table supplies a complete physical pointer. Operation
// owners validate the current range and retain its buffer before publication.
layout(constant_id = 10) const uint fixed_storage_count = 1u;
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_FIXED_STORAGE_SET 0
#else
#define VULFORMER_FIXED_STORAGE_SET 1
#endif
layout(std430, set = VULFORMER_FIXED_STORAGE_SET, binding = 0) buffer FixedStorageBuffer {
    uint words[];
} fixed_storage[fixed_storage_count];

float vulformer_fixed_load_f32(uvec2 address, uint element) {
    return uintBitsToFloat(fixed_storage[address.x].words[address.y + element]);
}
uvec4 vulformer_fixed_load_u32x4(uvec2 address, uint element) {
    uint first = address.y + element;
    return uvec4(fixed_storage[address.x].words[first],
                 fixed_storage[address.x].words[first + 1u],
                 fixed_storage[address.x].words[first + 2u],
                 fixed_storage[address.x].words[first + 3u]);
}
void vulformer_fixed_store_f32(uvec2 address, uint element, float value) {
    fixed_storage[address.x].words[address.y + element] = floatBitsToUint(value);
}
void vulformer_fixed_store_u32(uvec2 address, uint element, uint value) {
    fixed_storage[address.x].words[address.y + element] = value;
}
#define VULFORMER_HALFWORD_BASE(address) ((address).y)
#define VULFORMER_HALFWORD_WORD(address, word) fixed_storage[(address).x].words[word]

#endif // VULFORMER_BUFFER_DEVICE_ADDRESS

uint vulformer_fixed_load_u16(uvec2 address, uint element) {
    uint halfword = VULFORMER_HALFWORD_BASE(address) + element;
    uint packed = VULFORMER_HALFWORD_WORD(address, halfword >> 1u);
    return (packed >> ((halfword & 1u) * 16u)) & 65535u;
}
void vulformer_fixed_store_u16(uvec2 address, uint element, uint value) {
    uint halfword = VULFORMER_HALFWORD_BASE(address) + element;
    uint shift = (halfword & 1u) * 16u;
    uint mask = 65535u << shift;
    uint word = halfword >> 1u;
    // Distinct output lanes can own the two halves of one physical word.
    // A clear followed by an OR is not one transaction: a peer's later clear
    // can erase our halfword. Exchange the complete word instead.
    uint observed = atomicAdd(VULFORMER_HALFWORD_WORD(address, word), 0u);
    for (;;) {
        uint desired = (observed & ~mask) |
                       ((value & 65535u) << shift);
        uint previous = atomicCompSwap(VULFORMER_HALFWORD_WORD(address, word),
                                      observed, desired);
        if (previous == observed)
            break;
        observed = previous;
    }
}

#undef VULFORMER_HALFWORD_BASE
#undef VULFORMER_HALFWORD_WORD


#endif
