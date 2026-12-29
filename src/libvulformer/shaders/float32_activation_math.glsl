#ifndef VULFORMER_FLOAT32_ACTIVATION_MATH
#define VULFORMER_FLOAT32_ACTIVATION_MATH

float vulformer_float32_sigmoid(float value) {
    return 1.0 / (1.0 + exp(-value));
}

float vulformer_float32_gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x3)));
}

// Compensate rounding in 1+exp(x). Plain log(1+exp(x)) loses the entire
// result for negative x, which is observable after multiplication by exp(A).
// The caller supplies its source-defined softplus linear threshold.
float vulformer_float32_softplus(float value, float linear_threshold) {
    if (value > linear_threshold) return value;
    precise float exponential = exp(value);
    precise float sum = 1.0 + exponential;
    return sum == 1.0 ? exponential
                      : log(sum) * (exponential / (sum - 1.0));
}

#endif
