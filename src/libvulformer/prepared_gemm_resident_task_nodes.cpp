#include "prepared_gemm_resident_task_nodes.hpp"
#include "tensor_slice_lowering.hpp"
#include <utility>
#include <stdexcept>

namespace vulformer {

PreparedGemmResidentTaskNode::PreparedGemmResidentTaskNode(
    PreparedGemm prepared_gemm,
    PreparedGemmBufferSlice input,
    PreparedGemmBufferSlice output,
    int batch_size,
    std::string label
) : prepared_gemm_(std::move(prepared_gemm)),
    input_(std::move(input)),
    output_(std::move(output)),
    batch_size_(batch_size),
    label_(std::move(label)) {

    if (label_.empty()) {
        label_ = "PreparedGemmResidentTaskNode(" + prepared_gemm_.label() + ")";
    }
}

std::unique_ptr<PreparedGemmResidentTaskNode> PreparedGemmResidentTaskNode::from_tensor_handles(
    PreparedGemm prepared_gemm,
    const TensorHandle& input,
    const TensorHandle& output,
    int batch_size,
    std::string label
) {
    if (input.place() != prepared_gemm.place()) {
        throw std::runtime_error("PreparedGemmResidentTaskNode: input place mismatch");
    }
    if (output.place() != prepared_gemm.place()) {
        throw std::runtime_error("PreparedGemmResidentTaskNode: output place mismatch");
    }

    auto in_slice = tensor_handle_to_prepared_gemm_buffer_slice(input);
    auto out_slice = tensor_handle_to_prepared_gemm_buffer_slice(output);

    auto node = std::make_unique<PreparedGemmResidentTaskNode>(
        std::move(prepared_gemm),
        std::move(in_slice),
        std::move(out_slice),
        batch_size,
        std::move(label)
    );

    node->input_pin_ = input;
    node->output_pin_ = output;

    return node;
}

void PreparedGemmResidentTaskNode::run(TaskExecutionContext&) {
    PreparedGemmResidentExecutionRequest request;
    request.input = input_;
    request.output = output_;
    request.b = batch_size_;
    request.label = label_;

    prepared_gemm_.execute_resident(request);
}

} // namespace vulformer
