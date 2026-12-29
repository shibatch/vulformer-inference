#pragma once

#include "task_graph.hpp"
#include "gemm_backend.hpp"
#include "tensor_handle.hpp"
#include <string>
#include <memory>

namespace vulformer {

/**
 * @brief Activation function for resident elementwise operations.
 */
enum class ResidentActivationKind {
    Identity,
    Silu,
};

/**
 * @brief Returns a human-readable name for the activation kind.
 */
const char* to_string(ResidentActivationKind kind);

/**
 * @brief Request for a resident activation-multiply operation.
 * output[i] = activation(lhs[i]) * rhs[i]
 */
struct ResidentActivationMultiplyRequest {
    PreparedGemmBufferSlice lhs;
    PreparedGemmBufferSlice rhs;
    PreparedGemmBufferSlice output;

    int element_count = 0;
    ResidentActivationKind activation = ResidentActivationKind::Silu;

    void validate() const;
};

/**
 * @brief Executes a resident activation-multiply operation.
 *
 * Supports both CPU and Vulkan based on the place of the buffer slices.
 * All slices must reside on the same Place.
 */
void execute_resident_activation_multiply(
    const ResidentActivationMultiplyRequest& request,
    const std::string& label = "");

/**
 * @brief A task node that performs activation-multiplication on resident buffers.
 */
class ResidentActivationMultiplyTaskNode : public TaskGraphNode {
public:
    ResidentActivationMultiplyTaskNode(
        ResidentActivationMultiplyRequest request,
        std::string label = ""
    );

    /**
     * @brief Factory method that creates a node from TensorHandles.
     */
    static std::unique_ptr<ResidentActivationMultiplyTaskNode> from_tensor_handles(
        const TensorHandle& lhs,
        const TensorHandle& rhs,
        const TensorHandle& output,
        int n_elements,
        ResidentActivationKind activation = ResidentActivationKind::Silu,
        std::string label = ""
    );

    std::string_view debug_name() const override { return label_; }

    void run(TaskExecutionContext& context) override;

private:
    ResidentActivationMultiplyRequest request_;
    std::string label_;

    // Optional TensorHandle pins for lifetime safety
    TensorHandle lhs_pin_;
    TensorHandle rhs_pin_;
    TensorHandle output_pin_;
};

} // namespace vulformer
