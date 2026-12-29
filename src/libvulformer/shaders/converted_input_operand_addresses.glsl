#ifndef VULFORMER_CONVERTED_INPUT_OPERAND_ADDRESSES
#define VULFORMER_CONVERTED_INPUT_OPERAND_ADDRESSES

// Standalone conversion uses source/output ports0/1. In a projection's shared
// frame, port0 is converted input, port1 is GEMM output and port2 is the original
// source. Geometry derives all row/block addresses; neither shader needs an
// expanded per-row list or an independently owned scratch bank.
#ifdef VULFORMER_FIXED_STORAGE_PRIMARY
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 0
#define params push_constants
#include "invocation_operand_arguments.glsl"
#undef params
#define INPUT_BASE 0u
#define OUTPUT_BASE 0u
#elif defined(VULFORMER_INVOCATION_OPERANDS)
#ifndef VULFORMER_INVOCATION_ARGUMENT_BINDING
#define VULFORMER_INVOCATION_ARGUMENT_BINDING 2
#endif
#ifndef VULFORMER_CONVERSION_INPUT_PORT
#define VULFORMER_CONVERSION_INPUT_PORT 0u
#endif
#ifndef VULFORMER_CONVERSION_OUTPUT_PORT
#define VULFORMER_CONVERSION_OUTPUT_PORT 1u
#endif
#include "invocation_operand_arguments.glsl"
#define INPUT_BASE vulformer_invocation_offset(VULFORMER_CONVERSION_INPUT_PORT)
#define OUTPUT_BASE vulformer_invocation_offset(VULFORMER_CONVERSION_OUTPUT_PORT)
#else
#define INPUT_BASE push_constants.input_offset
#define OUTPUT_BASE push_constants.output_offset
#endif
#endif
