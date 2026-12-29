#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {

// --- Request Identity ---
// Scalar validity belongs to the identity, independently of runtime state.

struct RequestId {
  uint64_t value = 0;

  bool operator==(const RequestId &other) const { return value == other.value; }
  bool operator!=(const RequestId &other) const { return value != other.value; }
  bool operator<(const RequestId &other) const { return value < other.value; }

  std::string to_string() const;
  void validate() const {
    if (value == 0) {
      throw std::runtime_error("Invalid/unset RequestId (0)");
    }
  }
};

// --- Generation Limits ---

struct GenerationLimits {
    int max_new_tokens = 256;
    int min_new_tokens = 0;

    // Optional scheduling/reservation hint.
    // If 0, runtime may derive it from defaults.
    int expected_new_tokens = 0;

    void validate() const;
};

// --- Runtime Request Options ---

struct RuntimeRequestOptions {
    int priority = 0;

    bool allow_kv_growth = true;
    bool allow_replan = true;

    // If 0, runtime chooses.
    int initial_kv_reservation_tokens = 0;

    // If true, request may require full max_new_tokens reservation up front.
    bool require_full_token_budget_reservation = false;

    void validate() const;
};

// --- Request Runtime Options (Aggregate) ---

struct RequestRuntimeOptions {
    GenerationLimits generation;
    RuntimeRequestOptions runtime;

    void validate() const;
};

// --- Request Execution State ---

enum class RequestExecutionState {
    Waiting,
    Running,
    DeferredForKvCapacity,
    DeferredForWorkerCapacity,
    Finished,
    Cancelled,
};

const char* request_execution_state_name(RequestExecutionState state);

// --- Request Runtime State ---

struct RequestRuntimeState {
    RequestId request_id;

    int prompt_tokens = 0;
    int generated_tokens = 0;

    int max_new_tokens = 0;
    int expected_new_tokens = 0;

    int reserved_kv_tokens = 0;
    int committed_tokens = 0;

    RequestExecutionState state = RequestExecutionState::Waiting;

    void validate() const;

    // Computed methods
    int logical_max_tokens() const;
    int remaining_generation_tokens() const;
    int remaining_reserved_tokens() const;
    bool is_terminal() const;
};

// --- KV Reservation Accounting ---

enum class KvReservationFailureReason {
    None,
    InvalidRequest,
    CapacityExceeded,
    GrowthNotAllowed,
    FullReservationRequired,
};

const char* kv_reservation_failure_reason_name(KvReservationFailureReason reason);

struct KvReservationPolicy {
    bool allow_growth = true;

    void validate() const;
};

struct KvReservationStatus {
    bool ok = false;
    int reserved_tokens = 0;
    int remaining_reserved_tokens = 0;
    KvReservationFailureReason failure_reason = KvReservationFailureReason::None;
    std::string message;

    void validate() const;
};

/**
 * @brief Accounting-only table for KV reservations.
 *
 * This class tracks logical token reservations and does not allocate real memory.
 * It is NOT thread-safe.
 */
class KvReservationTable {
public:
    explicit KvReservationTable(int total_capacity_tokens);

    // Track per-request reserved KV token counts.
    // Returns failure if request is already present.
    KvReservationStatus reserve_initial(
        RequestId request,
        int tokens);

    // Ensures the request has at least required_tokens reserved.
    KvReservationStatus ensure_capacity(
        RequestId request,
        int required_tokens,
        const KvReservationPolicy& policy);

    // Removes the request reservation. Silent no-op if request unknown.
    void release(RequestId request);

    int total_reserved_tokens() const { return total_reserved_tokens_; }
    int reserved_tokens(RequestId request) const;

private:
    int total_capacity_tokens_ = 0;
    int total_reserved_tokens_ = 0;

    std::map<RequestId, int> reservations_;
};

// --- Helpers ---

int choose_initial_kv_reservation_tokens(
    const GenerationLimits& generation,
    const RuntimeRequestOptions& runtime,
    int default_expected_new_tokens);

} // namespace vulformer
