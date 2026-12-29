#include "transfer.hpp"
#include <stdexcept>
#include <cstring>
#include <sstream>

namespace vulformer {

const char* transfer_memory_kind_name(TransferMemoryKind kind) {
    switch (kind) {
        case TransferMemoryKind::CpuPageable: return "CpuPageable";
        case TransferMemoryKind::CpuPinned:   return "CpuPinned";
        case TransferMemoryKind::GpuDevice:    return "GpuDevice";
        case TransferMemoryKind::GpuStaging:   return "GpuStaging";
    }
    return "Unknown";
}

bool transfer_memory_kind_is_cpu_accessible(TransferMemoryKind kind) {
    return kind == TransferMemoryKind::CpuPageable || kind == TransferMemoryKind::CpuPinned;
}

bool transfer_memory_kind_is_gpu_memory(TransferMemoryKind kind) {
    return kind == TransferMemoryKind::GpuDevice || kind == TransferMemoryKind::GpuStaging;
}

void validate_transfer_location(const TransferLocation& location) {
    if (location.node_address.empty()) {
        throw std::runtime_error("TransferLocation: node_address must not be empty");
    }

    if (transfer_memory_kind_is_cpu_accessible(location.memory_kind)) {
        if (location.device_id != -1) {
            throw std::runtime_error("TransferLocation: CPU memory requires device_id == -1 (" +
                transfer_location_to_string(location) + ")");
        }
    } else if (transfer_memory_kind_is_gpu_memory(location.memory_kind)) {
        if (location.device_id < 0) {
            throw std::runtime_error("TransferLocation: GPU memory requires device_id >= 0 (" +
                transfer_location_to_string(location) + ")");
        }
    }
}

bool transfer_location_is_cpu_accessible(const TransferLocation& location) {
    return transfer_memory_kind_is_cpu_accessible(location.memory_kind);
}

bool transfer_location_is_gpu_memory(const TransferLocation& location) {
    return transfer_memory_kind_is_gpu_memory(location.memory_kind);
}

bool transfer_locations_are_same_node(const TransferLocation& a, const TransferLocation& b) {
    return a.node_address == b.node_address;
}

bool transfer_requires_network(const TransferLocation& src, const TransferLocation& dst) {
    return src.node_address != dst.node_address;
}

std::string transfer_location_to_string(const TransferLocation& location) {
    std::ostringstream oss;
    oss << "Location(" << location.node_address << ", device=" << location.device_id
        << ", kind=" << transfer_memory_kind_name(location.memory_kind) << ")";
    return oss.str();
}

const TransferLocation& TransferHostOwnedBuffer::validate_constructor_args(const TransferLocation& loc) {
    validate_transfer_location(loc);
    if (loc.node_address != kLocalOnlyNodeAddress) {
        throw std::runtime_error("TransferHostOwnedBuffer: explicit non-sentinel node address not supported yet (" +
            transfer_location_to_string(loc) + ")");
    }
    if (!transfer_location_is_cpu_accessible(loc)) {
        throw std::runtime_error("TransferHostOwnedBuffer: only CPU-accessible memory allowed (" +
            transfer_location_to_string(loc) + ")");
    }
    return loc;
}

TransferHostOwnedBuffer::TransferHostOwnedBuffer(const TransferLocation& loc, std::vector<std::byte>&& data)
    : location_(validate_constructor_args(loc)), storage_(std::move(data))
{
}

TransferResult execute_host_copy(const TransferRequest& request, const void* source_data, void* destination_data) {
    // Zero-byte rejection must happen before any early success return.
    if (request.size_bytes == 0) {
        throw std::runtime_error("TransferRequest: zero-byte transfer rejected");
    }

    validate_transfer_location(request.source.location);
    validate_transfer_location(request.destination.location);

    if (request.source.size_bytes < request.size_bytes) {
        throw std::runtime_error("TransferRequest: source buffer too small (" +
            std::to_string(request.source.size_bytes) + " < " + std::to_string(request.size_bytes) + ")");
    }
    if (request.destination.size_bytes < request.size_bytes) {
        throw std::runtime_error("TransferRequest: destination buffer too small (" +
            std::to_string(request.destination.size_bytes) + " < " + std::to_string(request.size_bytes) + ")");
    }

    if (request.source.location.node_address != kLocalOnlyNodeAddress ||
        request.destination.location.node_address != kLocalOnlyNodeAddress)
    {
        throw std::runtime_error("TransferRequest: explicit node-address execution is not implemented yet (" +
            transfer_location_to_string(request.source.location) + " -> " +
            transfer_location_to_string(request.destination.location) + ")");
    }

    if (transfer_location_is_gpu_memory(request.source.location) || transfer_location_is_gpu_memory(request.destination.location)) {
        throw std::runtime_error("TransferRequest: GPU transfer execution not implemented yet (" +
            transfer_location_to_string(request.source.location) + " -> " +
            transfer_location_to_string(request.destination.location) + ")");
    }

    if (!source_data) {
        throw std::runtime_error("TransferRequest: source data pointer is null");
    }
    if (!destination_data) {
        throw std::runtime_error("TransferRequest: destination data pointer is null");
    }

    // Execution
    std::memcpy(destination_data, source_data, request.size_bytes);

    return {request.size_bytes};
}

TransferHostOwnedBuffer execute_host_ownership_transfer(TransferHostOwnedBuffer&& buffer, const TransferLocation& expected_destination) {
    if (buffer.empty()) {
        throw std::runtime_error("TransferHostOwnershipRequest: rejected empty buffer");
    }

    validate_transfer_location(expected_destination);

    if (buffer.location() != expected_destination) {
        throw std::runtime_error("TransferHostOwnershipRequest: location mismatch for zero-copy ownership handoff (" +
            transfer_location_to_string(buffer.location()) + " -> " +
            transfer_location_to_string(expected_destination) + ")");
    }

    if (buffer.location().node_address != kLocalOnlyNodeAddress) {
        throw std::runtime_error("TransferHostOwnershipRequest: explicit node-address ownership handoff not implemented yet (" +
            transfer_location_to_string(buffer.location()) + ")");
    }

    return std::move(buffer);
}

TransferPlan build_direct_transfer_plan(const TransferRequest& request) {
    if (request.size_bytes == 0) {
        throw std::runtime_error("TransferPlan: zero-byte transfer rejected");
    }

    validate_transfer_location(request.source.location);
    validate_transfer_location(request.destination.location);

    if (request.source.size_bytes < request.size_bytes) {
        throw std::runtime_error("TransferPlan: source buffer too small");
    }
    if (request.destination.size_bytes < request.size_bytes) {
        throw std::runtime_error("TransferPlan: destination buffer too small");
    }

    if (request.source.location.node_address != kLocalOnlyNodeAddress ||
        request.destination.location.node_address != kLocalOnlyNodeAddress)
    {
        throw std::runtime_error("TransferPlan: explicit node-address route search not implemented yet");
    }

    if (transfer_location_is_gpu_memory(request.source.location) || transfer_location_is_gpu_memory(request.destination.location)) {
        throw std::runtime_error("TransferPlan: GPU route search not implemented yet");
    }

    TransferPlan plan;
    plan.segments.push_back({
        TransferOperationKind::CopyBytes,
        request.source.location,
        request.destination.location,
        request.size_bytes
    });
    return plan;
}

TransferPlan build_direct_host_ownership_transfer_plan(const TransferHostOwnedBuffer& buffer, const TransferLocation& expected_destination) {
    if (buffer.empty()) {
        throw std::runtime_error("TransferPlan: rejected empty buffer for ownership handoff");
    }

    validate_transfer_location(expected_destination);

    if (buffer.location() != expected_destination) {
         throw std::runtime_error("TransferPlan: ownership handoff requires matching locations in this PR");
    }

    TransferPlan plan;
    plan.segments.push_back({
        TransferOperationKind::MoveOwnership,
        buffer.location(),
        expected_destination,
        buffer.size()
    });
    return plan;
}

} // namespace vulformer
