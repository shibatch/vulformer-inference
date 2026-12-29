#pragma once

#include "scheduler/serving_scheduler_core.hpp"
#include <span>

namespace vulformer {

class EphemeralDeviceMicrobatch;

/**
 * @brief Factory function that validates the incoming ServingDeviceRound and constructs
 *        an EphemeralDeviceMicrobatch by ownership transfer.
 *
 * After validation, the descriptor adopts an existing ServingDeviceRound by
 * move, without rebuilding or copying its member list.
 */
EphemeralDeviceMicrobatch make_ephemeral_device_microbatch(ServingDeviceRound&& round);

/**
 * @brief EphemeralDeviceMicrobatch represents an immutable logical execution descriptor
 *        for one already-claimed device round.
 *
 * It is not a physical packed tensor microbatch.
 * Its purpose is to establish a clean type boundary between:
 *   - ServingSchedulerCore: logical scheduling and round claim
 *   - future execution planning: tensor requirements and physical packing
 *   - future backend executors: CPU/Vulkan execution
 *
 * Lifetime and ownership contract:
 * -----------------------------------------------------------------------------
 * EphemeralDeviceMicrobatch uniquely owns the moved logical round descriptor.
 *
 * It does not own scheduler request state.
 *
 * It does not own KV pages.
 *
 * It does not own model weights.
 *
 * It does not own input/output tensors.
 *
 * It does not own physical packed buffers.
 *
 * It does not perform completion commits.
 *
 * The contained ServingOperation values remain the identities used later for
 * member-by-member completion.
 *
 * The descriptor lifetime is limited to the execution handoff for the claimed
 * round.
 * -----------------------------------------------------------------------------
 */
class EphemeralDeviceMicrobatch {
public:
    EphemeralDeviceMicrobatch(const EphemeralDeviceMicrobatch&) = delete;
    EphemeralDeviceMicrobatch& operator=(const EphemeralDeviceMicrobatch&) = delete;

    EphemeralDeviceMicrobatch(EphemeralDeviceMicrobatch&&) noexcept = default;
    EphemeralDeviceMicrobatch& operator=(EphemeralDeviceMicrobatch&&) noexcept = default;

    const DeviceRoundCompatibilityKey& compatibility_key() const noexcept;
    int layer_index() const noexcept;
    int total_packed_rows() const noexcept;

    std::span<const ServingDeviceRoundMember> members() const noexcept;

    void validate() const;

private:
    explicit EphemeralDeviceMicrobatch(ServingDeviceRound&& round) noexcept;

    friend EphemeralDeviceMicrobatch make_ephemeral_device_microbatch(ServingDeviceRound&& round);

    ServingDeviceRound round_;
};

} // namespace vulformer
