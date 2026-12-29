// Shared invocation address words. The operation owner validates exact byte
// extents and retains the exclusively owned coherent bank through completion.
#ifndef VULFORMER_INVOCATION_OPERAND_ARGUMENTS
#define VULFORMER_INVOCATION_OPERAND_ARGUMENTS
#ifndef VULFORMER_INVOCATION_ARGUMENT_BINDING
#error VULFORMER_INVOCATION_ARGUMENT_BINDING is required
#endif
#ifndef VULFORMER_FIXED_STORAGE_PRIMARY
layout(std430, binding = VULFORMER_INVOCATION_ARGUMENT_BINDING) readonly buffer InvocationOperandArguments {
    uvec2 addresses[];
} invocation_arguments;
#endif
// Existing operations choose their recorded frame pointer without changing
// the shared complete-pointer layout or adding a descriptor binding.
#ifndef VULFORMER_INVOCATION_ARGUMENT_ADDRESS
#define VULFORMER_INVOCATION_ARGUMENT_ADDRESS params.argument_address
#endif
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
// An execution owner may publish the current bank through one stable root.
// Resolve it once, before any operand load; ordinary direct frames specialize
// this off and retain their existing instruction path.
layout(constant_id = 12) const bool vulformer_indirect_argument_bank = false;
uvec2 vulformer_current_argument_bank;
void vulformer_initialize_invocation_frame() {
    if (vulformer_indirect_argument_bank) {
        uvec2 root = VULFORMER_INVOCATION_ARGUMENT_ADDRESS;
#ifdef VULFORMER_BUFFER_DEVICE_ADDRESS
        vulformer_current_argument_bank = uvec2(
            vulformer_fixed_load_u32(root, 0u),
            vulformer_fixed_load_u32(root, 1u));
#else
        vulformer_current_argument_bank = uvec2(
            fixed_storage[root.x].words[root.y],
            fixed_storage[root.x].words[root.y + 1u]);
#endif
    }
}
#endif
// Keep the physical descriptor and its in-buffer element offset together.
// The caller's exact range and lifetime were checked before this frame was
// published; a descriptor ordinal on its own is never an operand address.
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
uvec2 vulformer_invocation_frame_address() {
    return vulformer_indirect_argument_bank
        ? vulformer_current_argument_bank : VULFORMER_INVOCATION_ARGUMENT_ADDRESS;
}
#endif

uvec2 vulformer_invocation_pointer(uint port) {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    uvec2 frame = vulformer_invocation_frame_address();
#ifdef VULFORMER_BUFFER_DEVICE_ADDRESS
    return uvec2(vulformer_fixed_load_u32(frame, port * 2u),
                 vulformer_fixed_load_u32(frame, port * 2u + 1u));
#else
    uint base = frame.y + port * 2u;
    return uvec2(fixed_storage[frame.x].words[base],
                 fixed_storage[frame.x].words[base + 1u]);
#endif
#else
    return invocation_arguments.addresses[port];
#endif
}
uint vulformer_invocation_offset(uint port) { return vulformer_invocation_pointer(port).y; }
#endif
