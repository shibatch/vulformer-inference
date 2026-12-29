#include "ffn_activation_plan.hpp"
#include "core/checked/checked.hpp"
#include "model_utils.hpp"
#include <stdexcept>

namespace vulformer {

FfnActivationPlan::FfnActivationPlan(int batch_size, int hidden_dim, int ffn_dim, const Place& place)
    : place_(place), batch_size_(batch_size), hidden_dim_(hidden_dim), ffn_dim_(ffn_dim) {

    if (batch_size <= 0 || hidden_dim <= 0 || ffn_dim <= 0) {
        throw std::runtime_error("FfnActivationPlan: batch_size, hidden_dim, and ffn_dim must be positive");
    }

    std::size_t b = static_cast<std::size_t>(batch_size);
    std::size_t h = static_cast<std::size_t>(hidden_dim);
    std::size_t f = static_cast<std::size_t>(ffn_dim);

    auto hidden_bytes = checked_mul(checked_mul(b, h), sizeof(float));
    auto ffn_bytes = checked_mul(checked_mul(b, f), sizeof(float));

    // Let's add 1KB padding to each to facilitate offset testing without needing multiple buffers.
    std::size_t padding = 1024;

    auto add_padding = [&](std::size_t bytes) {
        const auto result = checked::try_add(bytes, padding);
        if (!result) {
            throw std::runtime_error("FfnActivationPlan: Size overflow with padding");
        }
        return result.value();
    };

    input_hidden_ = std::make_unique<ScratchBuffer>(place_, add_padding(hidden_bytes), "ffn_input");
    gate_output_ = std::make_unique<ScratchBuffer>(place_, add_padding(ffn_bytes), "ffn_gate");
    up_output_ = std::make_unique<ScratchBuffer>(place_, add_padding(ffn_bytes), "ffn_up");
    intermediate_ = std::make_unique<ScratchBuffer>(place_, add_padding(ffn_bytes), "ffn_inter");
    down_output_ = std::make_unique<ScratchBuffer>(place_, add_padding(hidden_bytes), "ffn_down");
}

FfnActivationPlan::FfnActivationPlan(int batch_size, int hidden_dim, int ffn_dim, const Place& place, bool)
    : place_(place), batch_size_(batch_size), hidden_dim_(hidden_dim), ffn_dim_(ffn_dim) {
}

FfnActivationPlan FfnActivationPlan::from_tensor_arena(
    TensorArena& arena,
    int batch_size,
    int hidden_dim,
    int ffn_dim,
    std::size_t alignment_bytes
) {
    FfnActivationPlan plan(batch_size, hidden_dim, ffn_dim, arena.place(), true);

    plan.arena_input_ = arena.allocate(plan.input_desc(), alignment_bytes, "arena_input");
    plan.arena_gate_ = arena.allocate(plan.ffn_desc(), alignment_bytes, "arena_gate");
    plan.arena_up_ = arena.allocate(plan.ffn_desc(), alignment_bytes, "arena_up");
    plan.arena_multiply_ = arena.allocate(plan.ffn_desc(), alignment_bytes, "arena_multiply");
    plan.arena_down_output_ = arena.allocate(plan.input_desc(), alignment_bytes, "arena_down_output");

    return plan;
}

TensorDesc FfnActivationPlan::input_desc() const {
    return TensorDesc::f32({batch_size_, hidden_dim_});
}

TensorDesc FfnActivationPlan::ffn_desc() const {
    return TensorDesc::f32({batch_size_, ffn_dim_});
}

TensorHandle FfnActivationPlan::input_tensor_handle(std::size_t offset_bytes) const {
    if (arena_input_.is_valid()) {
        if (offset_bytes != 0) throw std::runtime_error("FfnActivationPlan: offset not supported for arena-backed handles");
        return arena_input_;
    }
    return input_hidden_->to_tensor_handle(input_desc(), offset_bytes);
}

TensorHandle FfnActivationPlan::gate_tensor_handle(std::size_t offset_bytes) const {
    if (arena_gate_.is_valid()) {
        if (offset_bytes != 0) throw std::runtime_error("FfnActivationPlan: offset not supported for arena-backed handles");
        return arena_gate_;
    }
    return gate_output_->to_tensor_handle(ffn_desc(), offset_bytes);
}

TensorHandle FfnActivationPlan::up_tensor_handle(std::size_t offset_bytes) const {
    if (arena_up_.is_valid()) {
        if (offset_bytes != 0) throw std::runtime_error("FfnActivationPlan: offset not supported for arena-backed handles");
        return arena_up_;
    }
    return up_output_->to_tensor_handle(ffn_desc(), offset_bytes);
}

TensorHandle FfnActivationPlan::multiply_tensor_handle(std::size_t offset_bytes) const {
    if (arena_multiply_.is_valid()) {
        if (offset_bytes != 0) throw std::runtime_error("FfnActivationPlan: offset not supported for arena-backed handles");
        return arena_multiply_;
    }
    return intermediate_->to_tensor_handle(ffn_desc(), offset_bytes);
}

TensorHandle FfnActivationPlan::down_output_tensor_handle(std::size_t offset_bytes) const {
    if (arena_down_output_.is_valid()) {
        if (offset_bytes != 0) throw std::runtime_error("FfnActivationPlan: offset not supported for arena-backed handles");
        return arena_down_output_;
    }
    return down_output_->to_tensor_handle(input_desc(), offset_bytes);
}

} // namespace vulformer
