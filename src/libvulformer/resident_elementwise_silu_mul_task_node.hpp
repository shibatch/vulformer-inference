#pragma once

#include "task_graph.hpp"
#include "gemm_backend.hpp"
#include "tensor_handle.hpp"
#include <string>
#include <memory>

namespace vulformer {

/**
 * @brief A task node that performs SiLU-gated elementwise multiplication on resident buffers.
 * output[i] = silu(gate[i]) * up[i]
 * silu(x) = x / (1 + exp(-x))
 */
class ResidentElementwiseSiluMulTaskNode : public TaskGraphNode {
public:
    ResidentElementwiseSiluMulTaskNode(
        PreparedGemmBufferSlice gate,
        PreparedGemmBufferSlice up,
        PreparedGemmBufferSlice output,
        int n_elements,
        std::string label = ""
    );

    /**
     * @brief Factory method that creates a node from TensorHandles.
     *
     * Internally lowers TensorHandles to PreparedGemmBufferSlices.
     * Validates that all inputs and outputs reside on the same Place.
     */
    static std::unique_ptr<ResidentElementwiseSiluMulTaskNode> from_tensor_handles(
        const TensorHandle& gate,
        const TensorHandle& up,
        const TensorHandle& output,
        int n_elements,
        std::string label = ""
    );

    std::string_view debug_name() const override { return label_; }

    void run(TaskExecutionContext& context) override;

private:
    void run_cpu();
    void run_vulkan();

    PreparedGemmBufferSlice gate_;
    PreparedGemmBufferSlice up_;
    PreparedGemmBufferSlice output_;
    int n_elements_;
    std::string label_;

    // TensorHandle pins for lifetime safety
    TensorHandle gate_pin_;
    TensorHandle up_pin_;
    TensorHandle output_pin_;
};

} // namespace vulformer
