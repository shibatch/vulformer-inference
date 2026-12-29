#include "cpu_task_nodes.hpp"
#include <stdexcept>
#include <utility>

namespace vulformer {

CpuPreparedGemmTaskNode::CpuPreparedGemmTaskNode(
    PreparedGemm prepared_gemm,
    float* output,
    const float* input,
    int batch_size,
    std::string label
) : prepared_gemm_(std::move(prepared_gemm)),
    output_(output),
    input_(input),
    batch_size_(batch_size),
    label_(std::move(label))
{
    if (batch_size_ < 0) {
        throw std::runtime_error("CpuPreparedGemmTaskNode: batch_size must be non-negative");
    }
    if (!prepared_gemm_.place().is_cpu()) {
        throw std::runtime_error("CpuPreparedGemmTaskNode: PreparedGemm must be for CPU place");
    }
    if (!prepared_gemm_.place().is_local_only()) {
        throw std::runtime_error("CpuPreparedGemmTaskNode: PreparedGemm must be for local place");
    }
}

void CpuPreparedGemmTaskNode::run(TaskExecutionContext&) {
    PreparedGemmExecutionRequest request;
    request.output = output_;
    request.input = input_;
    request.b = batch_size_;
    request.label = label_;

    prepared_gemm_.execute(request);
}

} // namespace vulformer
