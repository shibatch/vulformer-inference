#pragma once

#include "request_runtime.hpp"
#include <string>

namespace vulformer {

// --- KV Capacity Admission Decision ---

enum class KvCapacityAdmissionDecision {
    AdmitNow,
    Defer,
    RejectRequestTooLarge,
    RejectHugeRequestCapacityUnavailable,
    RejectNormalRequestCapacityUnavailable,
    RejectDegradedTierUnsupported,
    InvalidArgument,
};

const char* kv_capacity_admission_decision_name(KvCapacityAdmissionDecision decision);

// --- KV Capacity Admission Config ---

struct KvCapacityAdmissionConfig {
    int tokens_per_page = 0;

    // Maximum hot pages allowed for one request under the current hot-tier-only policy.
    int max_hot_pages_per_request = 0;

    // Requests needing at least this many pages are treated as huge.
    int huge_request_threshold_pages = 0;

    // Normal requests may be deferred under temporary pressure if this is true.
    bool allow_temporary_defer_for_normal_requests = true;

    // Future capacity paths. These are initially unsupported by implementation.
    bool file_backed_enabled = false;
    bool remote_kv_enabled = false;

    void validate() const;
};

// --- KV Capacity Admission Request ---

struct KvCapacityAdmissionRequest {
    RequestId request;
    int required_tokens = 0;

    void validate() const;
};

// --- KV Capacity Admission Result ---

struct KvCapacityAdmissionResult {
    KvCapacityAdmissionDecision decision =
        KvCapacityAdmissionDecision::InvalidArgument;

    int required_pages = 0;
    int free_hot_pages = 0;
    bool is_huge_request = false;
    std::string message;

    void validate() const;
};

// --- Admission Check ---

/**
 * @brief Side-effect-free helper to decide whether a request can be admitted now,
 * deferred, or rejected based on current hot-page capacity and policy.
 */
KvCapacityAdmissionResult admit_kv_capacity(
    const KvCapacityAdmissionConfig& config,
    const KvCapacityAdmissionRequest& request,
    int free_hot_pages);

} // namespace vulformer
