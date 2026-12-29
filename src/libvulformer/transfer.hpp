#pragma once

#include <string>
#include <vector>
#include <cstddef>
#include <memory>
#include <type_traits>

namespace vulformer {

inline constexpr const char* kLocalOnlyNodeAddress = "0.0.0.0";

enum class TransferMemoryKind {
    CpuPageable,
    CpuPinned,
    GpuDevice,
    GpuStaging
};

const char* transfer_memory_kind_name(TransferMemoryKind kind);
bool transfer_memory_kind_is_cpu_accessible(TransferMemoryKind kind);
bool transfer_memory_kind_is_gpu_memory(TransferMemoryKind kind);

struct TransferLocation {
    std::string node_address = kLocalOnlyNodeAddress;
    int device_id = -1;
    TransferMemoryKind memory_kind = TransferMemoryKind::CpuPageable;

    bool operator==(const TransferLocation& other) const {
        return node_address == other.node_address &&
               device_id == other.device_id &&
               memory_kind == other.memory_kind;
    }
    bool operator!=(const TransferLocation& other) const {
        return !(*this == other);
    }
};

void validate_transfer_location(const TransferLocation& location);
bool transfer_location_is_cpu_accessible(const TransferLocation& location);
bool transfer_location_is_gpu_memory(const TransferLocation& location);
bool transfer_locations_are_same_node(const TransferLocation& a, const TransferLocation& b);
bool transfer_requires_network(const TransferLocation& src, const TransferLocation& dst);
std::string transfer_location_to_string(const TransferLocation& location);

struct TransferBufferRef {
    TransferLocation location;
    std::size_t size_bytes = 0;
    std::string label;
};

enum class TransferOperationKind {
    CopyBytes,
    MoveOwnership
};

struct TransferRequest {
    TransferBufferRef source;
    TransferBufferRef destination;
    std::size_t size_bytes = 0;
    std::string label;
};

struct TransferResult {
    std::size_t bytes_transferred = 0;
};

struct TransferSegment {
    TransferOperationKind kind;
    TransferLocation source_location;
    TransferLocation destination_location;
    std::size_t size_bytes = 0;
};

struct TransferPlan {
    std::vector<TransferSegment> segments;
};

class TransferHostOwnedBuffer {
public:
    TransferHostOwnedBuffer() = default;
    TransferHostOwnedBuffer(const TransferLocation& loc, std::vector<std::byte>&& data);

    // Move-only
    TransferHostOwnedBuffer(const TransferHostOwnedBuffer&) = delete;
    TransferHostOwnedBuffer& operator=(const TransferHostOwnedBuffer&) = delete;
    TransferHostOwnedBuffer(TransferHostOwnedBuffer&&) noexcept = default;
    TransferHostOwnedBuffer& operator=(TransferHostOwnedBuffer&&) noexcept = default;

    const TransferLocation& location() const { return location_; }
    std::size_t size() const { return storage_.size(); }
    bool empty() const { return storage_.empty(); }
    const std::byte* data() const { return storage_.data(); }
    std::byte* data() { return storage_.data(); }

private:
    static const TransferLocation& validate_constructor_args(const TransferLocation& loc);

    TransferLocation location_;
    std::vector<std::byte> storage_;
};

static_assert(!std::is_copy_constructible_v<TransferHostOwnedBuffer>);
static_assert(!std::is_copy_assignable_v<TransferHostOwnedBuffer>);
static_assert(std::is_move_constructible_v<TransferHostOwnedBuffer>);
static_assert(std::is_move_assignable_v<TransferHostOwnedBuffer>);

struct TransferHostOwnershipResult {
    TransferHostOwnedBuffer buffer;
};

// Immediate synchronous host copy. Raw pointers are borrowed and must not be retained.
TransferResult execute_host_copy(const TransferRequest& request, const void* source_data, void* destination_data);

// Zero-copy ownership handoff for local host buffers.
TransferHostOwnedBuffer execute_host_ownership_transfer(TransferHostOwnedBuffer&& buffer, const TransferLocation& expected_destination);

TransferPlan build_direct_transfer_plan(const TransferRequest& request);
TransferPlan build_direct_host_ownership_transfer_plan(const TransferHostOwnedBuffer& buffer, const TransferLocation& expected_destination);

} // namespace vulformer
