#include "resident_elementwise_task_nodes.hpp"
#include "resident_elementwise.hpp"
#include "tensor_slice_lowering.hpp"
#include <utility>

namespace vulformer {

ResidentElementwiseMulTaskNode::ResidentElementwiseMulTaskNode(
    PreparedGemmBufferSlice lhs,
    PreparedGemmBufferSlice rhs,
    PreparedGemmBufferSlice output,
    int n_elements,
    std::string label
) : lhs_(std::move(lhs)),
    rhs_(std::move(rhs)),
    output_(std::move(output)),
    n_elements_(n_elements),
    label_(std::move(label)) {

    if (label_.empty()) {
        label_ = "ResidentElementwiseMulTaskNode";
    }
}

std::unique_ptr<ResidentElementwiseMulTaskNode> ResidentElementwiseMulTaskNode::from_tensor_handles(
    const TensorHandle& lhs,
    const TensorHandle& rhs,
    const TensorHandle& output,
    int n_elements,
    std::string label
) {
    ResidentActivationMultiplyRequest req;
    req.lhs = tensor_handle_to_prepared_gemm_buffer_slice(lhs);
    req.rhs = tensor_handle_to_prepared_gemm_buffer_slice(rhs);
    req.output = tensor_handle_to_prepared_gemm_buffer_slice(output);
    req.element_count = n_elements;
    req.activation = ResidentActivationKind::Identity;
    req.validate();

    auto node = std::make_unique<ResidentElementwiseMulTaskNode>(
        std::move(req.lhs),
        std::move(req.rhs),
        std::move(req.output),
        n_elements,
        std::move(label)
    );

    node->lhs_pin_ = lhs;
    node->rhs_pin_ = rhs;
    node->output_pin_ = output;

    return node;
}

void ResidentElementwiseMulTaskNode::run(TaskExecutionContext&) {
    ResidentActivationMultiplyRequest req;
    req.lhs = lhs_;
    req.rhs = rhs_;
    req.output = output_;
    req.element_count = n_elements_;
    req.activation = ResidentActivationKind::Identity;

    execute_resident_activation_multiply(req, label_);
}

} // namespace vulformer
