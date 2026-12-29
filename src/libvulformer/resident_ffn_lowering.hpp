#pragma once

#include "task_graph.hpp"
#include "gemm_backend.hpp"
#include "tensor_handle.hpp"
#include "tensor_arena.hpp"
#include <string>
#include <vector>

namespace vulformer {

/**
 * @brief Activation function for the resident FFN.
 */
enum class ResidentFfnActivationKind {
    MultiplyOnly, // synthetic multiply: gate * up
    SiluMultiply, // real FFN: silu(gate) * up
};

/**
 * @brief Specification for a batch-level resident FFN lowering.
 */
struct ResidentDenseFfnBatchLoweringSpec {
    Place place;
    std::size_t active_batch_size;
    std::size_t hidden_dim;
    std::size_t ffn_dim;
    ResidentFfnActivationKind activation_kind = ResidentFfnActivationKind::SiluMultiply;
};

/**
 * @brief Explicit plan for batch-level resident FFN storage and layout.
 *
 * This plan makes activation scratch ownership, byte layout, and
 * required sizes explicit at the batch level.
 */
struct ResidentDenseFfnBatchPlan {
    TensorHandle host_input;
    TensorHandle host_output;

    TensorHandle device_input;
    TensorHandle device_gate;
    TensorHandle device_up;
    TensorHandle device_activated;
    TensorHandle device_output;

    std::size_t active_batch_size;
    std::size_t hidden_dim;
    std::size_t ffn_dim;

    // Byte sizes for validation and allocation
    std::size_t hidden_batch_bytes;
    std::size_t ffn_batch_bytes;
    std::size_t total_device_bytes;

    /**
     * @brief Computes the required layout and sizes for a given spec.
     *
     * This does NOT allocate memory; it only calculates offsets and sizes.
     *
     * @param spec The lowering specification.
     * @return ResidentDenseFfnBatchPlan The computed plan.
     * @throws std::runtime_error on overflow or invalid dimensions.
     */
    static ResidentDenseFfnBatchPlan compute(const ResidentDenseFfnBatchLoweringSpec& spec);

    /**
     * @brief Realizes the plan by allocating or sub-allocating from arenas.
     *
     * @param host_arena Arena for host bridge buffers.
     * @param device_arena Arena for GPU-resident buffers.
     */
    void realize(TensorArena& host_arena, TensorArena& device_arena);

};

/**
 * @brief Parameters for constructing a dense FFN resident subgraph.
 */
struct ResidentFfnLoweringSpec {
    PreparedGemm gate_proj;
    PreparedGemm up_proj;
    PreparedGemm down_proj;

    TensorHandle host_input;
    TensorHandle host_output;

    TensorHandle device_input;
    TensorHandle device_gate;
    TensorHandle device_up;
    TensorHandle device_activated;
    TensorHandle device_output;

    int batch_size = 0;
    int hidden_dim = 0;
    int ffn_dim = 0;

    ResidentFfnActivationKind activation = ResidentFfnActivationKind::MultiplyOnly;

    Place place;

    std::string label;
};

/**
 * @brief Result of adding a resident FFN subgraph to a TaskGraph.
 */
struct ResidentFfnLoweringResult {
    TaskNodeId upload_node;
    TaskNodeId gate_node;
    TaskNodeId up_node;
    TaskNodeId multiply_node;
    TaskNodeId down_node;
    TaskNodeId download_node;

    TensorHandle device_input;
    TensorHandle gate_output;
    TensorHandle up_output;
    TensorHandle multiply_output;
    TensorHandle device_output;
};

/**
 * @brief Helper for constructing a dense FFN resident subgraph.
 *
 * This lowering supports dense gated SiLU FFN. Broader activation and
 * model variants remain future work.
 */
class ResidentFfnLowering {
public:
    /**
     * @brief Adds FFN resident task nodes and explicit transfers to the graph.
     *
     * @param graph The TaskGraph to modify.
     * @param spec The lowering specification.
     * @return ResidentFfnLoweringResult Node identifiers and allocated handles.
     * @throws std::runtime_error if validation fails or arena capacity is exceeded.
     */
    static ResidentFfnLoweringResult add_to_graph(
        TaskGraph& graph,
        const ResidentFfnLoweringSpec& spec);
};

} // namespace vulformer
