#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#include "tensor_handle.hpp"

#include <utility>

namespace vulformer {

// One completed local span's activation. The origin names the physical
// claim, while source names its covered endpoint. The coordinator retains
// this carrier until the exact following unit acquires its destination slot.
// Export/import tickets and their asynchronous drain remain provider-owned.
class PagedServiceActivationHandoff final {
public:
  PagedServiceActivationHandoff(ServingOperation origin,
                                ServingOperation source,
                                TensorHandle activation) noexcept
      : origin_(std::move(origin)), source_(std::move(source)),
        activation_(std::move(activation)) {
    if (!activation_.is_valid() || !same_job(origin_, source_) ||
        source_.unit_identity.unit_index < origin_.unit_identity.unit_index)
      process_fatal_invariant("local activation source association");
  }
  PagedServiceActivationHandoff(PagedServiceActivationHandoff &&) noexcept =
      default;
  PagedServiceActivationHandoff &
  operator=(PagedServiceActivationHandoff &&) noexcept = default;
  PagedServiceActivationHandoff(const PagedServiceActivationHandoff &) = delete;
  PagedServiceActivationHandoff &
  operator=(const PagedServiceActivationHandoff &) = delete;

  const ServingOperation &origin() const noexcept { return origin_; }
  const ServingOperation &source() const noexcept { return source_; }
  const TensorHandle &activation() const noexcept { return activation_; }

  // O(1) observation. A refusal leaves the exact source and payload intact.
  // This grants no scheduling, storage, transfer or provider authority.
  bool accepts_consumer(const ServingOperation &consumer) const noexcept {
    const auto next =
        checked::try_add(source_.unit_identity.unit_index, std::uint64_t{1});
    return activation_.is_valid() && same_job(source_, consumer) && next &&
           consumer.unit_identity.unit_index == next.value();
  }

private:
  static bool same_job(const ServingOperation &left,
                       const ServingOperation &right) noexcept {
    return left.request == right.request &&
           left.request_epoch == right.request_epoch && left.job == right.job &&
           left.model_instance == right.model_instance &&
           left.job_kind == right.job_kind &&
           left.unit_identity.request_id == right.unit_identity.request_id &&
           left.logical_token_begin == right.logical_token_begin &&
           left.token_count == right.token_count &&
           left.required_kv_tokens == right.required_kv_tokens &&
           left.unit_sequence == right.unit_sequence &&
           left.model_layer_count == right.model_layer_count;
  }

  ServingOperation origin_;
  ServingOperation source_;
  TensorHandle activation_;
};

} // namespace vulformer
