#pragma once

#include "task_graph.hpp"
#include "gemm_backend.hpp"
#include <string>

namespace vulformer {

/**
 * @brief A backend-neutral task node that executes a prepared GEMM using host-boundary pointers.
 *
 * This node holds a PreparedGemm and host pointers for input and output activations.
 * It is suitable for both CPU and Vulkan (synchronous host-boundary) prepared GEMMs.
 */
class PreparedGemmHostTaskNode : public TaskGraphNode {
public:
    PreparedGemmHostTaskNode(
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
