#ifndef VULFORMER_PROJECTION_WEIGHT_POINTERS
#define VULFORMER_PROJECTION_WEIGHT_POINTERS

// Resolve selected expert roots once per invocation. Stable model projections
// specialize this mode off; grouped atlas projections keep their existing ABI.
#if defined(VULFORMER_FIXED_STORAGE_PRIMARY) && !defined(VULFORMER_FIXED_GROUPED)
layout(constant_id = 11) const bool projection_invocation_weights = false;
uvec2 projection_weight_pointer;
uvec2 projection_bias_pointer;
#ifdef VULFORMER_PROJECTION_SEPARATE_SCALE
uvec2 projection_scale_pointer;
#endif
void vulformer_initialize_projection_weights() {
    vulformer_initialize_invocation_frame();
#ifdef VULFORMER_PROJECTION_ACTIVATION_POINTERS
    projection_input_pointer = vulformer_invocation_pointer(0u);
    projection_output_pointer = vulformer_invocation_pointer(1u);
#endif
    projection_weight_pointer = projection_invocation_weights
        ? vulformer_invocation_pointer(5u) : push_constants.weight_address;
    projection_bias_pointer = projection_invocation_weights
        ? vulformer_invocation_pointer(6u) : push_constants.bias_address;
#ifdef VULFORMER_PROJECTION_SEPARATE_SCALE
    projection_scale_pointer = projection_invocation_weights
        ? vulformer_invocation_pointer(7u) : push_constants.scale_address;
#endif
}
#else
void vulformer_initialize_projection_weights() {
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
    vulformer_initialize_invocation_frame();
#ifdef VULFORMER_PROJECTION_ACTIVATION_POINTERS
    projection_input_pointer = vulformer_invocation_pointer(0u);
    projection_output_pointer = vulformer_invocation_pointer(1u);
#endif
#endif
}
#endif

#endif
