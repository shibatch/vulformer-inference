#include "resident_elementwise_silu_mul_task_node.hpp"
#include "resident_elementwise.hpp"
#include "tensor_slice_lowering.hpp"
#include <utility>

namespace vulformer {

ResidentElementwiseSiluMulTaskNode::ResidentElementwiseSiluMulTaskNode(
    PreparedGemmBufferSlice gate,
    PreparedGemmBufferSlice up,
    PreparedGemmBufferSlice output,
    int n_elements,
    std::string label
) : gate_(std::move(gate)),
    up_(std::move(up)),
    output_(std::move(output)),
    n_elements_(n_elements),
    label_(std::move(label)) {

    if (label_.empty()) {
        label_ = "ResidentElementwiseSiluMulTaskNode";
    }
}

std::unique_ptr<ResidentElementwiseSiluMulTaskNode> ResidentElementwiseSiluMulTaskNode::from_tensor_handles(
    const TensorHandle& gate,
    const TensorHandle& up,
    const TensorHandle& output,
    int n_elements,
    std::string label
) {
    ResidentActivationMultiplyRequest req;
    req.lhs = tensor_handle_to_prepared_gemm_buffer_slice(gate);
    req.rhs = tensor_handle_to_prepared_gemm_buffer_slice(up);
    req.output = tensor_handle_to_prepared_gemm_buffer_slice(output);
    req.element_count = n_elements;
    req.activation = ResidentActivationKind::Silu;
    req.validate();

    auto node = std::make_unique<ResidentElementwiseSiluMulTaskNode>(
        std::move(req.lhs),
        std::move(req.rhs),
        std::move(req.output),
        n_elements,
        std::move(label)
    );

    node->gate_pin_ = gate;
    node->up_pin_ = up;
    node->output_pin_ = output;

    return node;
}

void ResidentElementwiseSiluMulTaskNode::run(TaskExecutionContext&) {
    ResidentActivationMultiplyRequest req;
    req.lhs = gate_;
    req.rhs = up_;
    req.output = output_;
    req.element_count = n_elements_;
    req.activation = ResidentActivationKind::Silu;

    execute_resident_activation_multiply(req, label_);
}

} // namespace vulformer
