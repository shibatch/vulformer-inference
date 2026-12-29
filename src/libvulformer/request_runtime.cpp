#include "request_runtime.hpp"
#include "core/checked/checked.hpp"
#include "model_utils.hpp"
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace vulformer {

// --- Identity Types ---

std::string RequestId::to_string() const {
    return "RequestId(" + std::to_string(value) + ")";
}

// --- Generation Limits ---

void GenerationLimits::validate() const {
    if (max_new_tokens <= 0) {
        throw std::runtime_error("max_new_tokens must be > 0");
    }
    if (min_new_tokens < 0) {
        throw std::runtime_error("min_new_tokens must be >= 0");
    }
    if (min_new_tokens > max_new_tokens) {
        throw std::runtime_error("min_new_tokens cannot exceed max_new_tokens");
    }
    if (expected_new_tokens < 0) {
        throw std::runtime_error("expected_new_tokens must be >= 0");
    }
    if (expected_new_tokens > max_new_tokens) {
        throw std::runtime_error("expected_new_tokens cannot exceed max_new_tokens");
    }
}

// --- Runtime Request Options ---

void RuntimeRequestOptions::validate() const {
    if (initial_kv_reservation_tokens < 0) {
        throw std::runtime_error("initial_kv_reservation_tokens must be >= 0");
    }
}

// --- Request Runtime Options (Aggregate) ---

void RequestRuntimeOptions::validate() const {
    generation.validate();
    runtime.validate();

    if (runtime.initial_kv_reservation_tokens > generation.max_new_tokens) {
        throw std::runtime_error("initial_kv_reservation_tokens cannot exceed max_new_tokens");
    }
}

// --- Request Execution State ---

const char* request_execution_state_name(RequestExecutionState state) {
    switch (state) {
        case RequestExecutionState::Waiting: return "Waiting";
        case RequestExecutionState::Running: return "Running";
        case RequestExecutionState::DeferredForKvCapacity: return "DeferredForKvCapacity";
        case RequestExecutionState::DeferredForWorkerCapacity: return "DeferredForWorkerCapacity";
        case RequestExecutionState::Finished: return "Finished";
        case RequestExecutionState::Cancelled: return "Cancelled";
    }
    return "Unknown";
}

// --- Request Runtime State ---

void RequestRuntimeState::validate() const {
    request_id.validate();

    if (prompt_tokens < 0) {
        throw std::runtime_error("prompt_tokens must be >= 0");
    }
    if (generated_tokens < 0) {
        throw std::runtime_error("generated_tokens must be >= 0");
    }
    if (max_new_tokens <= 0) {
        throw std::runtime_error("max_new_tokens must be > 0");
    }
    if (generated_tokens > max_new_tokens) {
        throw std::runtime_error("generated_tokens cannot exceed max_new_tokens");
    }
    if (expected_new_tokens < 0) {
        throw std::runtime_error("expected_new_tokens must be >= 0");
    }
    if (expected_new_tokens > max_new_tokens) {
        throw std::runtime_error("expected_new_tokens cannot exceed max_new_tokens");
    }
    if (reserved_kv_tokens < 0) {
        throw std::runtime_error("reserved_kv_tokens must be >= 0");
    }
    if (committed_tokens < 0) {
        throw std::runtime_error("committed_tokens must be >= 0");
    }
    if (committed_tokens > reserved_kv_tokens) {
        throw std::runtime_error("committed_tokens cannot exceed reserved_kv_tokens");
    }

    // committed_tokens <= prompt_tokens + generated_tokens
    // (Prompt tokens are also stored in KV)
    std::size_t total_tokens = checked_add(static_cast<std::size_t>(prompt_tokens),
                                           static_cast<std::size_t>(generated_tokens));
    const auto narrowed_total = checked::try_narrow<int>(total_tokens);
    if (!narrowed_total) {
        throw std::runtime_error("prompt_tokens + generated_tokens overflow: sum exceeds int max");
    }
    if (static_cast<std::size_t>(committed_tokens) > total_tokens) {
        throw std::runtime_error("committed_tokens cannot exceed (prompt_tokens + generated_tokens)");
    }
}

int RequestRuntimeState::logical_max_tokens() const {
    std::size_t total = checked_add(static_cast<std::size_t>(prompt_tokens),
                                    static_cast<std::size_t>(max_new_tokens));
    const auto narrowed_total = checked::try_narrow<int>(total);
    if (!narrowed_total) {
        throw std::runtime_error("logical_max_tokens overflow: sum exceeds int max");
    }
    return narrowed_total.value();
}

int RequestRuntimeState::remaining_generation_tokens() const {
    if (generated_tokens > max_new_tokens) return 0;
    return max_new_tokens - generated_tokens;
}

int RequestRuntimeState::remaining_reserved_tokens() const {
    if (committed_tokens > reserved_kv_tokens) return 0;
    return reserved_kv_tokens - committed_tokens;
}

bool RequestRuntimeState::is_terminal() const {
    return state == RequestExecutionState::Finished ||
           state == RequestExecutionState::Cancelled;
}

// --- KV Reservation Accounting ---

const char* kv_reservation_failure_reason_name(KvReservationFailureReason reason) {
    switch (reason) {
        case KvReservationFailureReason::None: return "None";
        case KvReservationFailureReason::InvalidRequest: return "InvalidRequest";
        case KvReservationFailureReason::CapacityExceeded: return "CapacityExceeded";
        case KvReservationFailureReason::GrowthNotAllowed: return "GrowthNotAllowed";
        case KvReservationFailureReason::FullReservationRequired: return "FullReservationRequired";
    }
    return "Unknown";
}

void KvReservationPolicy::validate() const {
    // Current policy has no fields that can be invalid (bool).
}

void KvReservationStatus::validate() const {
    if (reserved_tokens < 0) {
        throw std::runtime_error("reserved_tokens must be >= 0");
    }
    if (remaining_reserved_tokens < 0) {
        throw std::runtime_error("remaining_reserved_tokens must be >= 0");
    }
    if (ok) {
        if (failure_reason != KvReservationFailureReason::None) {
            throw std::runtime_error("ok=true but failure_reason is not None");
        }
    } else {
        if (failure_reason == KvReservationFailureReason::None) {
            throw std::runtime_error("ok=false but failure_reason is None");
        }
    }
}

KvReservationTable::KvReservationTable(int total_capacity_tokens)
    : total_capacity_tokens_(total_capacity_tokens) {
    if (total_capacity_tokens < 0) {
        throw std::runtime_error("total_capacity_tokens must be >= 0");
    }
}

KvReservationStatus KvReservationTable::reserve_initial(RequestId request, int tokens) {
    request.validate();
    if (tokens < 0) {
        return {false, 0, 0, KvReservationFailureReason::InvalidRequest, "Tokens must be >= 0"};
    }

    if (reservations_.count(request) > 0) {
        return {false, 0, 0, KvReservationFailureReason::InvalidRequest, "Request already reserved"};
    }

    if (checked_add(static_cast<std::size_t>(total_reserved_tokens_), static_cast<std::size_t>(tokens)) >
        static_cast<std::size_t>(total_capacity_tokens_)) {
        return {false, 0, 0, KvReservationFailureReason::CapacityExceeded, "Not enough capacity"};
    }

    reservations_[request] = tokens;
    total_reserved_tokens_ += tokens;

    return {true, tokens, tokens, KvReservationFailureReason::None, ""};
}

KvReservationStatus KvReservationTable::ensure_capacity(
    RequestId request,
    int required_tokens,
    const KvReservationPolicy& policy) {

    request.validate();
    policy.validate();

    if (required_tokens < 0) {
        return {false, 0, 0, KvReservationFailureReason::InvalidRequest, "required_tokens must be >= 0"};
    }

    if (reservations_.count(request) == 0) {
        return {false, 0, 0, KvReservationFailureReason::InvalidRequest, "Request not found"};
    }

    int current = reservations_[request];
    if (current >= required_tokens) {
        return {true, current, current, KvReservationFailureReason::None, ""};
    }

    if (!policy.allow_growth) {
        return {false, current, current, KvReservationFailureReason::GrowthNotAllowed, "Growth not allowed by policy"};
    }

    int growth = required_tokens - current;
    if (checked_add(static_cast<std::size_t>(total_reserved_tokens_), static_cast<std::size_t>(growth)) >
        static_cast<std::size_t>(total_capacity_tokens_)) {
        return {false, current, current, KvReservationFailureReason::CapacityExceeded, "Not enough capacity for growth"};
    }

    reservations_[request] = required_tokens;
    total_reserved_tokens_ += growth;

    return {true, required_tokens, required_tokens, KvReservationFailureReason::None, ""};
}

void KvReservationTable::release(RequestId request) {
    auto it = reservations_.find(request);
    if (it != reservations_.end()) {
        total_reserved_tokens_ -= it->second;
        reservations_.erase(it);
    }
}

int KvReservationTable::reserved_tokens(RequestId request) const {
    auto it = reservations_.find(request);
    if (it != reservations_.end()) {
        return it->second;
    }
    return 0;
}

// --- Helpers ---

int choose_initial_kv_reservation_tokens(
    const GenerationLimits& generation,
    const RuntimeRequestOptions& runtime,
    int default_expected_new_tokens) {

    generation.validate();
    runtime.validate();

    if (default_expected_new_tokens < 0) {
        throw std::runtime_error("default_expected_new_tokens must be >= 0");
    }

    if (runtime.initial_kv_reservation_tokens > generation.max_new_tokens) {
        throw std::runtime_error("initial_kv_reservation_tokens cannot exceed max_new_tokens");
    }

    if (runtime.require_full_token_budget_reservation) {
        return generation.max_new_tokens;
    }

    if (runtime.initial_kv_reservation_tokens > 0) {
        return runtime.initial_kv_reservation_tokens;
    }

    if (generation.expected_new_tokens > 0) {
        return generation.expected_new_tokens;
    }

    return std::min(default_expected_new_tokens, generation.max_new_tokens);
}

} // namespace vulformer
