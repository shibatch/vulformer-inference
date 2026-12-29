#include "resident_ffn_lowering.hpp"
#include "core/checked/checked.hpp"
#include "ffn_activation_plan.hpp"
#include "tensor_slice_lowering.hpp"
#include "vulkan_transfer_task_nodes.hpp"
#include "prepared_gemm_resident_task_nodes.hpp"
#include "resident_elementwise_task_nodes.hpp"
#include "resident_elementwise_silu_mul_task_node.hpp"
#include "model_utils.hpp"
#include <stdexcept>
#include <limits>

namespace vulformer {

ResidentDenseFfnBatchPlan ResidentDenseFfnBatchPlan::compute(const ResidentDenseFfnBatchLoweringSpec& spec) {
    if (spec.active_batch_size == 0 || spec.hidden_dim == 0 || spec.ffn_dim == 0) {
        throw std::runtime_error("ResidentDenseFfnBatchPlan: dimensions must be positive");
    }

    spec.place.validate();
    if (!spec.place.is_gpu()) {
        throw std::runtime_error("ResidentDenseFfnBatchPlan: currently requires a GPU place for resident execution");
    }

    const auto active_batch_int =
        checked::try_narrow<int>(spec.active_batch_size);
    const auto hidden_int = checked::try_narrow<int>(spec.hidden_dim);
    const auto ffn_int = checked::try_narrow<int>(spec.ffn_dim);
    if (!active_batch_int || !hidden_int || !ffn_int) {
        throw std::runtime_error("ResidentDenseFfnBatchPlan: dimensions exceed int capacity");
    }

    const auto active_batch_int64 =
        checked::try_narrow<int64_t>(spec.active_batch_size);
    const auto hidden_int64 = checked::try_narrow<int64_t>(spec.hidden_dim);
    const auto ffn_int64 = checked::try_narrow<int64_t>(spec.ffn_dim);
    if (!active_batch_int64 || !hidden_int64 || !ffn_int64) {
        throw std::runtime_error("ResidentDenseFfnBatchPlan: dimensions exceed int64_t capacity");
    }

    ResidentDenseFfnBatchPlan plan;
    plan.active_batch_size = spec.active_batch_size;
    plan.hidden_dim = spec.hidden_dim;
    plan.ffn_dim = spec.ffn_dim;

    plan.hidden_batch_bytes = checked_mul(checked_mul(spec.active_batch_size, spec.hidden_dim), sizeof(float));
    plan.ffn_batch_bytes = checked_mul(checked_mul(spec.active_batch_size, spec.ffn_dim), sizeof(float));

    // Align each buffer to 64 bytes for safety
    std::size_t align = 64;
    auto align_up = [align](std::size_t sz) {
        const auto result = checked::try_add(sz, align - 1);
        if (!result) {
            throw std::runtime_error("ResidentDenseFfnBatchPlan: alignment overflow");
        }
        return result.value() & ~(align - 1);
    };

    std::size_t total = 0;
    total = checked_add(total, align_up(plan.hidden_batch_bytes)); // device_input
    total = checked_add(total, align_up(plan.ffn_batch_bytes));    // device_gate
    total = checked_add(total, align_up(plan.ffn_batch_bytes));    // device_up
    total = checked_add(total, align_up(plan.ffn_batch_bytes));    // device_activated
    total = checked_add(total, align_up(plan.hidden_batch_bytes)); // device_output

    plan.total_device_bytes = total;

    return plan;
}

void ResidentDenseFfnBatchPlan::realize(TensorArena& host_arena, TensorArena& device_arena) {
    // Basic invariant check: compute() must have been called with valid dimensions.
    if (active_batch_size == 0 || hidden_dim == 0 || ffn_dim == 0) {
        throw std::runtime_error("ResidentDenseFfnBatchPlan::realize: dimensions must be positive (ensure compute() was called)");
    }

    const auto active_batch_int64 = checked::try_narrow<int64_t>(active_batch_size);
    const auto hidden_int64 = checked::try_narrow<int64_t>(hidden_dim);
    const auto ffn_int64 = checked::try_narrow<int64_t>(ffn_dim);
    if (!active_batch_int64 || !hidden_int64 || !ffn_int64) {
        throw std::runtime_error("ResidentDenseFfnBatchPlan::realize: dimensions exceed int64_t capacity");
    }

    std::size_t align = 64;
    TensorDesc hidden_desc =
        TensorDesc::f32({active_batch_int64.value(), hidden_int64.value()});
    TensorDesc ffn_desc =
        TensorDesc::f32({active_batch_int64.value(), ffn_int64.value()});

    host_input = host_arena.allocate(hidden_desc, align, "host_input");
    host_output = host_arena.allocate(hidden_desc, align, "host_output");

#ifdef VULFORMER_ENABLE_VULKAN
    device_input = device_arena.allocate(hidden_desc, align, "device_input");
    device_gate = device_arena.allocate(ffn_desc, align, "device_gate");
    device_up = device_arena.allocate(ffn_desc, align, "device_up");
    device_activated = device_arena.allocate(ffn_desc, align, "device_activated");
    device_output = device_arena.allocate(hidden_desc, align, "device_output");
#endif
}

namespace {

void validate_spec(const ResidentFfnLoweringSpec& spec) {
    if (spec.batch_size <= 0 || spec.hidden_dim <= 0 || spec.ffn_dim <= 0) {
        throw std::runtime_error("ResidentFfnLowering: dimensions must be positive");
    }

    if (!spec.gate_proj || !spec.up_proj || !spec.down_proj) {
        throw std::runtime_error("ResidentFfnLowering: GEMM handles must be valid");
    }

    auto validate_gemm = [&](const PreparedGemm& gemm, int in, int out, const std::string& name) {
        if (gemm.place() != spec.place) {
            throw std::runtime_error("ResidentFfnLowering: " + name + " GEMM place mismatch");
        }
        if (gemm.input_dim() != in || gemm.output_dim() != out) {
            throw std::runtime_error("ResidentFfnLowering: " + name + " GEMM dimension mismatch");
        }
    };

    validate_gemm(spec.gate_proj, spec.hidden_dim, spec.ffn_dim, "gate");
    validate_gemm(spec.up_proj, spec.hidden_dim, spec.ffn_dim, "up");
    validate_gemm(spec.down_proj, spec.ffn_dim, spec.hidden_dim, "down");

    auto validate_device_handle = [&](const TensorHandle& h, const TensorDesc& expected, const std::string& name) {
        if (!h.is_valid()) {
            throw std::runtime_error("ResidentFfnLowering: " + name + " handle is invalid");
        }
        if (h.place() != spec.place) {
            throw std::runtime_error("ResidentFfnLowering: " + name + " handle place mismatch");
        }
        if (h.desc() != expected) {
            throw std::runtime_error("ResidentFfnLowering: " + name + " handle descriptor mismatch");
        }
    };

    TensorDesc hidden_desc = TensorDesc::f32({static_cast<int64_t>(spec.batch_size), static_cast<int64_t>(spec.hidden_dim)});
    TensorDesc ffn_desc = TensorDesc::f32({static_cast<int64_t>(spec.batch_size), static_cast<int64_t>(spec.ffn_dim)});

    validate_device_handle(spec.device_input, hidden_desc, "device_input");
    validate_device_handle(spec.device_gate, ffn_desc, "device_gate");
    validate_device_handle(spec.device_up, ffn_desc, "device_up");
    validate_device_handle(spec.device_activated, ffn_desc, "device_activated");
    validate_device_handle(spec.device_output, hidden_desc, "device_output");

    if (!spec.host_input.is_valid() || !spec.host_input.storage()->is_host_storage()) {
        throw std::runtime_error("ResidentFfnLowering: host_input must be host storage");
    }
    if (!spec.host_output.is_valid() || !spec.host_output.storage()->is_host_storage()) {
        throw std::runtime_error("ResidentFfnLowering: host_output must be host storage");
    }

    auto expected_input_desc = TensorDesc::f32({static_cast<int64_t>(spec.batch_size), static_cast<int64_t>(spec.hidden_dim)});
    if (spec.host_input.desc() != expected_input_desc) {
        throw std::runtime_error("ResidentFfnLowering: host_input descriptor mismatch");
    }
    if (spec.host_output.desc() != expected_input_desc) {
        throw std::runtime_error("ResidentFfnLowering: host_output descriptor mismatch");
    }
}

} // namespace

ResidentFfnLoweringResult ResidentFfnLowering::add_to_graph(
    TaskGraph& graph,
    const ResidentFfnLoweringSpec& spec
) {
    validate_spec(spec);

    ResidentFfnLoweringResult result;
    result.device_input = spec.device_input;
    result.gate_output = spec.device_gate;
    result.up_output = spec.device_up;
    result.multiply_output = spec.device_activated;
    result.device_output = spec.device_output;

    // 2. Create task nodes
    std::string prefix = spec.label.empty() ? "" : (spec.label + "/");

#ifndef VULFORMER_ENABLE_VULKAN
    // If Vulkan is disabled, we don't have transfer nodes for CPU resident execution yet
    // because CPU resident GEMM currently uses host pointers directly.
    throw std::runtime_error("ResidentFfnLowering: currently requires VULFORMER_ENABLE_VULKAN");
#else
    auto t_upload = make_host_to_vulkan_transfer_task_from_tensor_handles(
        spec.host_input, result.device_input, prefix + "upload");
    auto t_download = make_vulkan_to_host_transfer_task_from_tensor_handles(
        result.device_output, spec.host_output, prefix + "download");

    auto t_gate = PreparedGemmResidentTaskNode::from_tensor_handles(
        spec.gate_proj, result.device_input, result.gate_output, spec.batch_size, prefix + "gate");
    auto t_up = PreparedGemmResidentTaskNode::from_tensor_handles(
        spec.up_proj, result.device_input, result.up_output, spec.batch_size, prefix + "up");
    std::size_t mul_elements_sz = checked_mul(static_cast<std::size_t>(spec.batch_size), static_cast<std::size_t>(spec.ffn_dim));
    const auto mul_elements_result = checked::try_narrow<int>(mul_elements_sz);
    if (!mul_elements_result) {
        throw std::runtime_error("ResidentFfnLowering: multiply element count exceeds int capacity");
    }
    const int mul_elements = mul_elements_result.value();

    std::unique_ptr<TaskGraphNode> t_multiply;
    if (spec.activation == ResidentFfnActivationKind::MultiplyOnly) {
        t_multiply = ResidentElementwiseMulTaskNode::from_tensor_handles(
            result.gate_output, result.up_output, result.multiply_output,
            mul_elements, prefix + "multiply");
    } else if (spec.activation == ResidentFfnActivationKind::SiluMultiply) {
        t_multiply = ResidentElementwiseSiluMulTaskNode::from_tensor_handles(
            result.gate_output, result.up_output, result.multiply_output,
            mul_elements, prefix + "multiply");
    } else {
        throw std::runtime_error("ResidentFfnLowering: unsupported activation kind");
    }
    auto t_down = PreparedGemmResidentTaskNode::from_tensor_handles(
        spec.down_proj, result.multiply_output, result.device_output, spec.batch_size, prefix + "down");

    // 3. Add nodes to graph
    result.upload_node = graph.add_node(std::move(t_upload));
    result.gate_node = graph.add_node(std::move(t_gate));
    result.up_node = graph.add_node(std::move(t_up));
    result.multiply_node = graph.add_node(std::move(t_multiply));
    result.down_node = graph.add_node(std::move(t_down));
    result.download_node = graph.add_node(std::move(t_download));

    // 4. Set dependencies
    graph.add_dependency(result.upload_node, result.gate_node);
    graph.add_dependency(result.upload_node, result.up_node);
    graph.add_dependency(result.gate_node, result.multiply_node);
    graph.add_dependency(result.up_node, result.multiply_node);
    graph.add_dependency(result.multiply_node, result.down_node);
    graph.add_dependency(result.down_node, result.download_node);

    return result;
#endif
}

} // namespace vulformer
