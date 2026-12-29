#include "scheduler/ephemeral_device_microbatch.hpp"
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace vulformer {

// Compile-time assertions to verify type properties
static_assert(!std::is_copy_constructible_v<EphemeralDeviceMicrobatch>,
              "EphemeralDeviceMicrobatch must not be copy constructible");
static_assert(!std::is_copy_assignable_v<EphemeralDeviceMicrobatch>,
              "EphemeralDeviceMicrobatch must not be copy assignable");
static_assert(std::is_nothrow_move_constructible_v<EphemeralDeviceMicrobatch>,
              "EphemeralDeviceMicrobatch must be no-throw move constructible");
static_assert(std::is_nothrow_move_assignable_v<EphemeralDeviceMicrobatch>,
              "EphemeralDeviceMicrobatch must be no-throw move assignable");

EphemeralDeviceMicrobatch::EphemeralDeviceMicrobatch(ServingDeviceRound&& round) noexcept
    : round_(std::move(round)) {}

const DeviceRoundCompatibilityKey& EphemeralDeviceMicrobatch::compatibility_key() const noexcept {
    return round_.compatibility_key;
}

int EphemeralDeviceMicrobatch::layer_index() const noexcept {
    return round_.layer_index;
}

int EphemeralDeviceMicrobatch::total_packed_rows() const noexcept {
    return round_.total_packed_rows;
}

std::span<const ServingDeviceRoundMember> EphemeralDeviceMicrobatch::members() const noexcept {
    return std::span<const ServingDeviceRoundMember>(round_.members.data(), round_.members.size());
}

void EphemeralDeviceMicrobatch::validate() const {
    // Delegate to ServingDeviceRound::validate() which covers almost all logical invariants:
    // - non-empty members
    // - valid compatibility key and layer index
    // - matching layers and keys across members
    // - first starts at 0, no gaps, no overlaps
    // - final matches total_packed_rows
    // - uniqueness of operations, requests, and jobs
    round_.validate();

    // Positive total_packed_rows check
    if (round_.total_packed_rows <= 0) {
        throw std::runtime_error("EphemeralDeviceMicrobatch validation failed: total_packed_rows must be positive");
    }

    // A physical microbatch may contain only operations explicitly routed to the device domain.
    for (const auto& member : round_.members) {
        if (member.operation.execution_domain != ServingExecutionDomain::Device) {
            throw std::runtime_error("EphemeralDeviceMicrobatch validation failed: every operation must use the Device execution domain");
        }
    }
}

EphemeralDeviceMicrobatch make_ephemeral_device_microbatch(ServingDeviceRound&& round) {
    // Validate the incoming ServingDeviceRound before ownership transfer
    round.validate();
    if (round.total_packed_rows <= 0) {
        throw std::runtime_error("make_ephemeral_device_microbatch failed: total_packed_rows must be positive");
    }

    // Move-adopt the valid round
    return EphemeralDeviceMicrobatch(std::move(round));
}

} // namespace vulformer
