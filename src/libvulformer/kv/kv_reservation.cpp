#include "kv/kv_reservation.hpp"
#include "model_utils.hpp"
#include <stdexcept>

namespace vulformer {

int KvPageReservationConfig::total_token_capacity() const {
    return checked_token_mul(total_pages, tokens_per_page);
}

void KvPageReservationConfig::validate() const {
    if (total_pages <= 0) {
        throw std::runtime_error("KvPageReservationConfig: total_pages must be positive");
    }
    if (tokens_per_page <= 0) {
        throw std::runtime_error("KvPageReservationConfig: tokens_per_page must be positive");
    }
    total_token_capacity();
}

// --- Page Reservation Status ---

const char* kv_page_reservation_failure_reason_name(KvPageReservationFailureReason reason) {
    switch (reason) {
        case KvPageReservationFailureReason::None: return "None";
        case KvPageReservationFailureReason::InvalidRequest: return "InvalidRequest";
        case KvPageReservationFailureReason::InvalidArgument: return "InvalidArgument";
        case KvPageReservationFailureReason::DuplicateRequest: return "DuplicateRequest";
        case KvPageReservationFailureReason::UnknownRequest: return "UnknownRequest";
        case KvPageReservationFailureReason::TransientCapacityExceeded: return "TransientCapacityExceeded";
        case KvPageReservationFailureReason::PermanentCapacityExceeded: return "PermanentCapacityExceeded";
    }
    return "Unknown";
}

void KvPageReservationStatus::validate() const {
    if (pages_added < 0) throw std::runtime_error("KvPageReservationStatus: pages_added < 0");
    if (request_page_count < 0) throw std::runtime_error("KvPageReservationStatus: request_page_count < 0");
    if (free_pages < 0) throw std::runtime_error("KvPageReservationStatus: free_pages < 0");

    if (ok) {
        if (failure_reason != KvPageReservationFailureReason::None) {
            throw std::runtime_error("KvPageReservationStatus: ok=true but failure_reason != None");
        }
        if (fixed_layout_blocked) {
            throw std::runtime_error("KvPageReservationStatus: successful growth has a blocked fixed layout");
        }
    } else {
        if (failure_reason == KvPageReservationFailureReason::None) {
            throw std::runtime_error("KvPageReservationStatus: ok=false but failure_reason == None");
        }
    }
}

// --- Page Reservation Table ---

} // namespace vulformer
