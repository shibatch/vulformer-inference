#pragma once

#include "task_graph.hpp"
#include "gemm_backend.hpp"
#include "tensor_handle.hpp"
#include <string>
#include <memory>

namespace vulformer {

/**
 * @brief A backend-neutral task node that executes a prepared GEMM using resident buffer slices.
 *
 * This node holds a PreparedGemm and buffer slices for input and output activations.
 * The input and output must be resident on the execution Place.
 */
class PreparedGemmResidentTaskNode : public TaskGraphNode {
public:
    PreparedGemmResidentTaskNode(
        PreparedGemm prepared_gemm,
        PreparedGemmBufferSlice input,
        PreparedGemmBufferSlice output,
        int batch_size,
        std::string label = ""
    );

    /**
     * @brief Factory method that creates a node from TensorHandles.
     *
     * Internally lowers TensorHandles to PreparedGemmBufferSlices.
     * Validates that both input and output reside on the same Place as the GEMM.
     */
    static std::unique_ptr<PreparedGemmResidentTaskNode> from_tensor_handles(
        PreparedGemm prepared_gemm,
        const TensorHandle& input,
        const TensorHandle& output,
        int batch_size,
        std::string label = ""
    );

    std::string_view debug_name() const override { return label_; }

    void run(TaskExecutionContext& context) override;

private:
    PreparedGemm prepared_gemm_;
    PreparedGemmBufferSlice input_;
    PreparedGemmBufferSlice output_;
    int batch_size_;
    std::string label_;

    // Optional TensorHandle pins for lifetime safety
    TensorHandle input_pin_;
    TensorHandle output_pin_;
};

} // namespace vulformer
