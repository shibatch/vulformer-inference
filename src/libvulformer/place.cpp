#include "place.hpp"
#include <stdexcept>
#include <sstream>

namespace vulformer {

const char* place_device_kind_name(PlaceDeviceKind kind) {
    switch (kind) {
        case PlaceDeviceKind::Cpu: return "Cpu";
        case PlaceDeviceKind::Gpu: return "Gpu";
    }
    return "Unknown";
}

Place Place::local_cpu() {
    return Place{kLocalOnlyPlaceNodeAddress, PlaceDeviceKind::Cpu, -1};
}

Place Place::local_gpu(int device_id) {
    return Place{kLocalOnlyPlaceNodeAddress, PlaceDeviceKind::Gpu, device_id};
}

bool Place::is_cpu() const {
    return device_kind == PlaceDeviceKind::Cpu;
}

bool Place::is_gpu() const {
    return device_kind == PlaceDeviceKind::Gpu;
}

bool Place::is_local_only() const {
    return node_address == kLocalOnlyPlaceNodeAddress;
}

bool Place::requires_remote_execution() const {
    return !is_local_only();
}

std::string Place::to_string() const {
    std::ostringstream oss;
    oss << "Place{node=" << node_address
        << ", kind=" << place_device_kind_name(device_kind)
        << ", device_id=" << device_id << "}";
    return oss.str();
}

void Place::validate() const {
    if (node_address.empty()) {
        throw std::runtime_error("validate_place: node_address must not be empty");
    }

    if (device_kind == PlaceDeviceKind::Cpu) {
        if (device_id != -1) {
            std::ostringstream oss;
            oss << "validate_place: Cpu place requires device_id == -1: " << to_string();
            throw std::runtime_error(oss.str());
        }
    } else if (device_kind == PlaceDeviceKind::Gpu) {
        if (device_id < 0) {
            std::ostringstream oss;
            oss << "validate_place: Gpu place requires device_id >= 0: " << to_string();
            throw std::runtime_error(oss.str());
        }
    }
}

} // namespace vulformer
