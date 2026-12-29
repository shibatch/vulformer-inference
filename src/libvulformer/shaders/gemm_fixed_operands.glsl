#ifndef VULFORMER_GEMM_FIXED_OPERANDS
#define VULFORMER_GEMM_FIXED_OPERANDS

#define VULFORMER_BUFFER_DEVICE_ADDRESS 1
#include "fixed_storage_activation.glsl"
#if VULFORMER_INPUT_STORAGE != 0
// Fixed-table reads already decode the packed activation to Float32.
float vulformer_load_activation(float value) { return value; }
#endif
#ifndef VULFORMER_FIXED_STORAGE_DIRECT
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 4
#include "invocation_operand_arguments.glsl"
// Every frame-backed projection receives coefficients as invocation data.
uvec2 gemm_input_pointer;
uvec2 gemm_output_pointer;
uvec2 gemm_weight_pointer;
uvec2 gemm_bias_pointer;
#define GEMM_INITIALIZE_WEIGHT_POINTER() vulformer_initialize_invocation_frame(); gemm_input_pointer = vulformer_invocation_pointer(0u); gemm_output_pointer = vulformer_invocation_pointer(1u); gemm_weight_pointer = vulformer_invocation_pointer(2u)
#define GEMM_INITIALIZE_BIAS_POINTER() gemm_bias_pointer = vulformer_invocation_pointer(3u)
#define GEMM_WEIGHT_POINTER gemm_weight_pointer
#define GEMM_BIAS_POINTER gemm_bias_pointer
#define GEMM_WEIGHT_INDEX(index) (index)
#define GEMM_INPUT_POINTER gemm_input_pointer
#define GEMM_OUTPUT_POINTER gemm_output_pointer
#else
#define GEMM_INPUT_POINTER params.input_address
#define GEMM_OUTPUT_POINTER params.output_address
#define GEMM_WEIGHT_POINTER params.weight_address
#define GEMM_BIAS_POINTER params.bias_address
#define GEMM_INITIALIZE_WEIGHT_POINTER()
#define GEMM_INITIALIZE_BIAS_POINTER()
#define GEMM_WEIGHT_INDEX(index) (index)
#endif
#define GEMM_INPUT_AT(index) vulformer_fixed_load_activation(GEMM_INPUT_POINTER, (index))
#define GEMM_WEIGHT_AT(index) vulformer_fixed_load_f32(GEMM_WEIGHT_POINTER, (index))
// BF16 uses the complete byte pointer, including an odd halfword origin.
#define GEMM_WEIGHT_HALF(index) vulformer_fixed_load_u16(GEMM_WEIGHT_POINTER, (index))
#define GEMM_BIAS_AT(index) vulformer_fixed_load_f32(GEMM_BIAS_POINTER, (index))
#define GEMM_STORE_OUTPUT(index, value) vulformer_fixed_store_activation(GEMM_OUTPUT_POINTER, (index), (value))

#endif
