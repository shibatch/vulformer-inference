#include "prepared_gemm_task_nodes.hpp"
#include <stdexcept>
#include <utility>

namespace vulformer {

PreparedGemmHostTaskNode::PreparedGemmHostTaskNode(
    PreparedGemm prepared_gemm,
    float* output,
    const float* input,
    int batch_size,
    std::string label
) : prepared_gemm_(std::move(prepared_gemm)),
    output_(output),
    input_(input),
    batch_size_(batch_size),
    label_(std::move(label)) {
    if (!prepared_gemm_) {
        throw std::runtime_error("PreparedGemmHostTaskNode: null prepared_gemm");
    }
}

void PreparedGemmHostTaskNode::run(TaskExecutionContext&) {
    PreparedGemmExecutionRequest request;
    request.output = output_;
    request.input = input_;
    request.b = batch_size_;
    request.label = label_;

    prepared_gemm_.execute(request);
}

} // namespace vulformer
