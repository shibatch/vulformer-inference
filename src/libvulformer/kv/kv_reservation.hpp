#pragma once

#include "request_runtime.hpp"
#include <cstddef>
#include <optional>
#include <string>

namespace vulformer {

// --- Page Reservation Config ---

struct KvPageReservationConfig {
    int total_pages = 0;
    int tokens_per_page = 0;

    int total_token_capacity() const;
    void validate() const;
};

// --- Page Reservation Status ---

enum class KvPageReservationFailureReason {
    None,
    InvalidRequest,
    InvalidArgument,
    DuplicateRequest,
    UnknownRequest,
    TransientCapacityExceeded,
    PermanentCapacityExceeded,
};

const char* kv_page_reservation_failure_reason_name(KvPageReservationFailureReason reason);

struct KvPageReservationStatus {
    bool ok = false;
    int pages_added = 0;
    int request_page_count = 0;
    int free_pages = 0;
    KvPageReservationFailureReason failure_reason = KvPageReservationFailureReason::None;
    std::string message;
    // Composite reservations identify the owner that rejected the request.
    std::optional<std::size_t> owner_index = std::nullopt;
    // Exact fixed-pool growth intervals were unavailable even if aggregate
    // free bytes were sufficient.
    bool fixed_layout_blocked = false;

    void validate() const;
};

} // namespace vulformer
