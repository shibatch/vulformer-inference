#pragma once
#include <vector>
#include <string>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <algorithm>

inline void vulformer_debug_check_floats(const float* data, size_t count, const std::string& source_name, const std::string& tensor_name) {
#ifdef DEBUG
    for (size_t i = 0; i < count; ++i) {
        float val = data[i];
        bool is_nan = std::isnan(val);
        bool is_inf = std::isinf(val);
        bool is_too_large = std::abs(val) > 1e+10f;

        if (is_nan || is_inf || is_too_large) {
            std::cerr << "[DEBUG] Potential file corruption detected in: " << source_name << std::endl;
            if (!tensor_name.empty()) {
                std::cerr << "Tensor: " << tensor_name << std::endl;
            }
            std::cerr << "Reason: ";
            if (is_nan) std::cerr << "NaN (Not a Number)";
            else if (is_inf) std::cerr << "Inf (Infinity)";
            else std::cerr << "Absolute value too large (> 1e+10)";

            std::cerr << " at index " << i << std::endl;
            std::cerr << "Value: " << val << std::endl;

            std::cerr << "First 10 elements of the tensor:" << std::endl;
            for (size_t j = 0; j < std::min(count, (size_t)10); ++j) {
                std::cerr << "[" << j << "]: " << data[j] << (j == 9 || j == count - 1 ? "" : ", ");
            }
            std::cerr << std::endl;
            std::abort();
        }
    }
#endif
}
