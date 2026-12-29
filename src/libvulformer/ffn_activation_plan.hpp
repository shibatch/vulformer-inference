#pragma once

#include "place.hpp"
#include "scratch_buffer.hpp"
#include "tensor_handle.hpp"
#include "tensor_arena.hpp"
#include <memory>
#include <string>

namespace vulformer {

/**
 * @brief Small helper for allocating and managing scratch buffers for a synthetic FFN pipeline.
 */
class FfnActivationPlan {
public:
    FfnActivationPlan(int batch_size, int hidden_dim, int ffn_dim, const Place& place);

private:
    // Internal constructor for arena-backed plan that avoids ScratchBuffer allocations
    FfnActivationPlan(int batch_size, int hidden_dim, int ffn_dim, const Place& place, bool);

public:
    /**
     * @brief Factory method that allocates all activations from a TensorArena.
     */
    static FfnActivationPlan from_tensor_arena(
        TensorArena& arena,
        int batch_size,
        int hidden_dim,
        int ffn_dim,
        std::size_t alignment_bytes = 0
    );


    ScratchBuffer& input_hidden() { return *input_hidden_; }
    ScratchBuffer& gate_output() { return *gate_output_; }
    ScratchBuffer& up_output() { return *up_output_; }
    ScratchBuffer& intermediate() { return *intermediate_; }
    ScratchBuffer& down_output() { return *down_output_; }

    TensorDesc input_desc() const;
    TensorDesc ffn_desc() const;

    TensorHandle input_tensor_handle(std::size_t offset_bytes = 0) const;
    TensorHandle gate_tensor_handle(std::size_t offset_bytes = 0) const;
    TensorHandle up_tensor_handle(std::size_t offset_bytes = 0) const;
    TensorHandle multiply_tensor_handle(std::size_t offset_bytes = 0) const;
    TensorHandle down_output_tensor_handle(std::size_t offset_bytes = 0) const;

    // Arena-backed handles
    TensorHandle arena_input_;
    TensorHandle arena_gate_;
    TensorHandle arena_up_;
    TensorHandle arena_multiply_;
    TensorHandle arena_down_output_;

private:
    Place place_;
    int batch_size_;
    int hidden_dim_;
    int ffn_dim_;

    std::unique_ptr<ScratchBuffer> input_hidden_;
    std::unique_ptr<ScratchBuffer> gate_output_;
    std::unique_ptr<ScratchBuffer> up_output_;
    std::unique_ptr<ScratchBuffer> intermediate_;
    std::unique_ptr<ScratchBuffer> down_output_;
};

} // namespace vulformer
