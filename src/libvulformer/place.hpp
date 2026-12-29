#pragma once

#include <string>

namespace vulformer {

/**
 * @brief Identifies the same local-only node address sentinel as the transfer module.
 * Intentionally duplicated to keep the Place module independent from TransferLocation.
 */
inline constexpr const char* kLocalOnlyPlaceNodeAddress = "0.0.0.0";

/**
 * @brief Execution device kind.
 * Describes where computation (like GEMM) executes.
 */
enum class PlaceDeviceKind {
    Cpu,
    Gpu,
};

const char* place_device_kind_name(PlaceDeviceKind kind);

/**
 * @brief Execution location abstraction.
 * Describes where a computation task executes.
 *
 * Distinct from TransferLocation, which describes where a buffer lives.
 */
struct Place {
    std::string node_address = kLocalOnlyPlaceNodeAddress;
    PlaceDeviceKind device_kind = PlaceDeviceKind::Cpu;
    int device_id = -1;

    static Place local_cpu();
    static Place local_gpu(int device_id = 0);

    bool is_cpu() const;
    bool is_gpu() const;
    bool is_local_only() const;
    bool requires_remote_execution() const;
    std::string to_string() const;
    void validate() const;

    bool operator==(const Place& other) const {
        return node_address == other.node_address &&
               device_kind == other.device_kind &&
               device_id == other.device_id;
    }
    bool operator!=(const Place& other) const {
        return !(*this == other);
    }
    bool operator<(const Place& other) const {
        if (node_address != other.node_address) return node_address < other.node_address;
        if (device_kind != other.device_kind) return device_kind < other.device_kind;
        return device_id < other.device_id;
    }
};

} // namespace vulformer
