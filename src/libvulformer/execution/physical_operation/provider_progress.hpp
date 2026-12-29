#pragma once

#include "execution/protocol/model_execution_protocol.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <cstddef>
#include <optional>

namespace vulformer {

// Top-composition ownership for one admitted provider operation. This value
// retains scheduler attribution while the provider owns readiness. It carries
// no architecture sequencing policy and is consumed exactly once by the
// service progress owner.
struct ProviderPendingOperation {
  ProviderSubmissionIdentity submission;
  ServingOperation serving;

  bool is_valid() const noexcept {
    return submission.is_valid() &&
           serving.unit_identity.request_id == submission.request &&
           serving.request_epoch == submission.request_epoch &&
           serving.model_operation.is_valid();
  }
};

struct ProviderOperationResumption {
  ProviderPendingOperation pending;
  ProviderReadyRoute ready;
  std::optional<ProviderCompletionDisposition> retired_disposition;

  bool is_valid() const noexcept {
    return pending.is_valid() && ready.is_valid() &&
           pending.submission.provider == ready.provider &&
           pending.submission.request == ready.request &&
           pending.submission.request_epoch == ready.request_epoch &&
           pending.submission.slot == ready.slot;
  }
};

// A provider route may already have been claimed into its request before an
// earlier round is resumed. Keep that claimed route visible to the service
// wait predicate so coalesced publications cannot strand a later round.
template <typename PendingRounds, typename HasClaimedRoute>
bool has_resumable_provider_round(
    const PendingRounds &rounds, HasClaimedRoute &&has_claimed_route) noexcept {
  for (const auto &round : rounds) {
    bool ready = true;
    for (std::size_t index = 0; index < round.ready.size(); ++index) {
      if (!round.ready[index] && !has_claimed_route(round, index)) {
        ready = false;
        break;
      }
    }
    if (ready)
      return true;
  }
  return false;
}

} // namespace vulformer
