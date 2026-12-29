#pragma once

#include "task_graph.hpp"
#include "gemm_backend.hpp"
#include <string>

namespace vulformer {

/**
 * @brief A physical task node that executes a prepared GEMM on the local CPU.
 *
 * This node is explicitly for CPU/local-host execution and holds borrowed host pointers
 * for input and output activations. It does not perform transfers or allocations.
 */
class CpuPreparedGemmTaskNode : public TaskGraphNode {
public:
    CpuPreparedGemmTaskNode(
        PreparedGemm prepared_gemm,
        float* output,
        const float* input,
        int batch_size,
        std::string label = ""
    );

    std::string_view debug_name() const override { return label_; }

    void run(TaskExecutionContext& context) override;

private:
    PreparedGemm prepared_gemm_;
    float* output_;
    const float* input_;
    int batch_size_;
    std::string label_;
};

} // namespace vulformer
