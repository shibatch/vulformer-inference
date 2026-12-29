#include "model_utils.hpp"
#include <vector>
#include <cstring>

namespace vulformer {
    void permute_weights(float* weights, int n_heads, int head_size, int dim) {
        std::vector<float> tmp(n_heads * head_size * dim);
        for (int h = 0; h < n_heads; h++) {
            for (int i = 0; i < head_size; i++) {
                int src_idx = i;
                int dst_idx = (i % (head_size / 2)) * 2 + (i / (head_size / 2));
                for (int j = 0; j < dim; j++) {
                    tmp[(h * head_size + dst_idx) * dim + j] = weights[(h * head_size + src_idx) * dim + j];
                }
            }
        }
        std::memcpy(weights, tmp.data(), tmp.size() * sizeof(float));
    }
}
