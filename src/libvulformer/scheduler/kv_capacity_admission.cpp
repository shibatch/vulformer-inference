#include "scheduler/kv_capacity_admission.hpp"
#include "model_utils.hpp"
#include <stdexcept>
#include <algorithm>

namespace vulformer {

const char* kv_capacity_admission_decision_name(KvCapacityAdmissionDecision decision) {
    switch (decision) {
        case KvCapacityAdmissionDecision::AdmitNow:
            return "AdmitNow";
        case KvCapacityAdmissionDecision::Defer:
            return "Defer";
        case KvCapacityAdmissionDecision::RejectRequestTooLarge:
            return "RejectRequestTooLarge";
        case KvCapacityAdmissionDecision::RejectHugeRequestCapacityUnavailable:
            return "RejectHugeRequestCapacityUnavailable";
        case KvCapacityAdmissionDecision::RejectNormalRequestCapacityUnavailable:
            return "RejectNormalRequestCapacityUnavailable";
        case KvCapacityAdmissionDecision::RejectDegradedTierUnsupported:
            return "RejectDegradedTierUnsupported";
        case KvCapacityAdmissionDecision::InvalidArgument:
            return "InvalidArgument";
    }
    return "Unknown";
}

void KvCapacityAdmissionConfig::validate() const {
    if (tokens_per_page <= 0) {
        throw std::runtime_error("tokens_per_page must be > 0");
    }
    if (max_hot_pages_per_request <= 0) {
        throw std::runtime_error("max_hot_pages_per_request must be > 0");
    }
    if (huge_request_threshold_pages <= 0) {
        throw std::runtime_error("huge_request_threshold_pages must be > 0");
    }
    if (huge_request_threshold_pages > max_hot_pages_per_request) {
        throw std::runtime_error("huge_request_threshold_pages cannot exceed max_hot_pages_per_request");
    }
}

void KvCapacityAdmissionRequest::validate() const {
    request.validate();
    if (required_tokens < 0) {
        throw std::runtime_error("required_tokens must be >= 0");
    }
}

void KvCapacityAdmissionResult::validate() const {
    if (required_pages < 0) {
        throw std::runtime_error("required_pages must be >= 0");
    }
    if (free_hot_pages < 0) {
        throw std::runtime_error("free_hot_pages must be >= 0");
    }

    // Check for valid enum value
    if (decision < KvCapacityAdmissionDecision::AdmitNow ||
        decision > KvCapacityAdmissionDecision::InvalidArgument) {
        throw std::runtime_error("Unknown decision enum value");
    }

    if (decision != KvCapacityAdmissionDecision::AdmitNow &&
        decision != KvCapacityAdmissionDecision::Defer &&
        message.empty()) {
        throw std::runtime_error("Rejections or invalid results must have a non-empty message");
    }
}

KvCapacityAdmissionResult admit_kv_capacity(
    const KvCapacityAdmissionConfig& config,
    const KvCapacityAdmissionRequest& request,
    int free_hot_pages) {

    KvCapacityAdmissionResult result;
    result.decision = KvCapacityAdmissionDecision::InvalidArgument;
    result.free_hot_pages = free_hot_pages;
    result.required_pages = 0;
    result.is_huge_request = false;

    // 1. Basic Parameter/Config Validation (No exceptions thrown, return structured error)
    try {
        config.validate();
    } catch (const std::exception& e) {
        result.message = std::string("Config validation failed: ") + e.what();
        return result;
    }

    try {
        request.validate();
    } catch (const std::exception& e) {
        result.message = std::string("Request validation failed: ") + e.what();
        return result;
    }

    if (free_hot_pages < 0) {
        result.message = "free_hot_pages must be >= 0";
        return result;
    }

    // 2. Safe Ceiling Division with Overflow Check
    int required_pages = 0;
    try {
        required_pages = ceil_div_tokens_to_pages(request.required_tokens, config.tokens_per_page);
    } catch (const std::exception& e) {
        result.message = std::string("Required pages calculation failed: ") + e.what();
        return result;
    }

    result.required_pages = required_pages;

    // 3. Huge Request Classification
    bool is_huge = (required_pages >= config.huge_request_threshold_pages);
    result.is_huge_request = is_huge;

    // 4. Request Too Large Policy
    if (required_pages > config.max_hot_pages_per_request) {
        result.decision = KvCapacityAdmissionDecision::RejectRequestTooLarge;
        result.message = "Required page count (" + std::to_string(required_pages) +
                         ") exceeds maximum allowed pages per request (" +
                         std::to_string(config.max_hot_pages_per_request) + ")";
        return result;
    }

    // 5. Normal vs Huge Request Policy
    if (is_huge) {
        if (free_hot_pages >= required_pages) {
            result.decision = KvCapacityAdmissionDecision::AdmitNow;
            return result;
        }

        // Hot pages are insufficient.
        // Check future degraded tier config first (which are unsupported in this PR).
        if (config.file_backed_enabled || config.remote_kv_enabled) {
            result.decision = KvCapacityAdmissionDecision::RejectDegradedTierUnsupported;
            result.message = "Huge request requires degraded/external capacity tier, but degraded tiers are unsupported";
            return result;
        }

        // Otherwise reject with explicit huge-capacity error.
        result.decision = KvCapacityAdmissionDecision::RejectHugeRequestCapacityUnavailable;
        result.message = "Huge request required pages (" + std::to_string(required_pages) +
                         ") not immediately available in hot tier (free pages: " +
                         std::to_string(free_hot_pages) + ")";
        return result;
    } else {
        // Normal request policy
        if (free_hot_pages >= required_pages) {
            result.decision = KvCapacityAdmissionDecision::AdmitNow;
            return result;
        }

        if (config.allow_temporary_defer_for_normal_requests) {
            result.decision = KvCapacityAdmissionDecision::Defer;
            result.message = "Normal request deferred under temporary KV capacity pressure";
            return result;
        }

        result.decision = KvCapacityAdmissionDecision::RejectNormalRequestCapacityUnavailable;
        result.message = "Normal request capacity rejected: temporary defer is disabled and hot pages (" +
                         std::to_string(free_hot_pages) + ") are insufficient for required pages (" +
                         std::to_string(required_pages) + ")";
        return result;
    }
}

} // namespace vulformer
